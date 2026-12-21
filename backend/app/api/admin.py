"""
admin.py
~~~~~~~~
Admin-only routes (the user must have role 'admin'):

  Accounts
    GET  /admin/users                   all accounts, with how many projects each has
    POST /admin/users                   create an account (user or admin)
    PUT  /admin/users/{id}/password     set a new password for an account
    PUT  /admin/users/{id}/role         make an account admin / normal user
    PUT  /admin/users/{id}/active       enable / disable an account

  Projects nobody can see
    GET  /admin/orphan-projects         projects in the database that belong to nobody
    POST /admin/orphan-projects/delete  delete the selected ones for good

  Leftover data
    GET  /admin/leftovers               folders on the disk whose project is gone
    POST /admin/leftovers/delete        delete the selected folders

Deleting a project from the screen removes its database rows, but its folders
on the disk (uploaded images, trained models) can stay behind. The leftovers
routes find those folders and delete the ones the admin selects.
"""
import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import settings
from ..database import get_db
from ..models.image import Image
from ..models.project import Project
from ..models.user import User
from .auth import get_admin_user, hash_password

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


# ── Accounts ───────────────────────────────────────────────────────

class AdminCreateUser(BaseModel):
    email: EmailStr
    name: str = Field(..., min_length=1, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = "user"


class AdminSetPassword(BaseModel):
    password: str = Field(..., min_length=8, max_length=128)


class AdminSetRole(BaseModel):
    role: str


class AdminSetActive(BaseModel):
    is_active: bool


def _user_dict(user: User, project_count: int) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "name": user.name,
        "role": user.role or "user",
        "is_active": bool(user.is_active),
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "project_count": project_count,
    }


async def _get_user(user_id: str, db: AsyncSession) -> User:
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


async def _active_admin_count(db: AsyncSession) -> int:
    result = await db.execute(
        select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True))
    )
    return result.scalar_one()


@router.get("/users")
async def list_users(admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    counts = await db.execute(
        select(Project.user_id, func.count(Project.id)).group_by(Project.user_id)
    )
    project_counts = {user_id: n for user_id, n in counts.all()}
    result = await db.execute(select(User).order_by(User.created_at))
    return [_user_dict(u, project_counts.get(u.id, 0)) for u in result.scalars().all()]


@router.post("/users", status_code=201)
async def create_user(data: AdminCreateUser, admin: User = Depends(get_admin_user),
                      db: AsyncSession = Depends(get_db)):
    if data.role not in ("user", "admin"):
        raise HTTPException(status_code=400, detail="Role must be 'user' or 'admin'")
    email = data.email.lower().strip()
    existing = await db.execute(select(User).where(User.email == email))
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Email already registered")
    user = User(
        email=email,
        name=data.name.strip(),
        hashed_password=hash_password(data.password),
        role=data.role,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    logger.info("Admin %s created account %s (%s)", admin.email, user.email, user.role)
    return _user_dict(user, 0)


@router.put("/users/{user_id}/password")
async def set_user_password(user_id: str, data: AdminSetPassword,
                            admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    user = await _get_user(user_id, db)
    user.hashed_password = hash_password(data.password)
    await db.commit()
    logger.info("Admin %s set a new password for %s", admin.email, user.email)
    return {"message": "Password updated"}


@router.put("/users/{user_id}/role")
async def set_user_role(user_id: str, data: AdminSetRole,
                        admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    if data.role not in ("user", "admin"):
        raise HTTPException(status_code=400, detail="Role must be 'user' or 'admin'")
    user = await _get_user(user_id, db)
    if user.role == "admin" and data.role != "admin" and await _active_admin_count(db) <= 1:
        raise HTTPException(status_code=400, detail="There must be at least one active admin")
    user.role = data.role
    await db.commit()
    return {"message": "Role updated", "role": user.role}


@router.put("/users/{user_id}/active")
async def set_user_active(user_id: str, data: AdminSetActive,
                          admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    user = await _get_user(user_id, db)
    if not data.is_active and user.role == "admin" and await _active_admin_count(db) <= 1:
        raise HTTPException(status_code=400, detail="There must be at least one active admin")
    user.is_active = data.is_active
    await db.commit()
    return {"message": "Account updated", "is_active": user.is_active}


# ── Projects that belong to nobody ─────────────────────────────────
# The project list on screen shows only the projects of the logged-in user.
# A project with no owner (user_id empty) or whose owner account no longer
# exists is in the database but cannot be seen by anyone.

async def _orphan_projects(db: AsyncSession) -> list:
    owner_ids = select(User.id)
    result = await db.execute(
        select(Project).where((Project.user_id.is_(None)) | (Project.user_id.not_in(owner_ids)))
    )
    return list(result.scalars().all())


@router.get("/orphan-projects")
async def list_orphan_projects(admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    items = []
    for project in await _orphan_projects(db):
        image_count = await db.execute(select(func.count()).select_from(Image).where(Image.project_id == project.id))
        items.append({
            "id": project.id,
            "name": project.name,
            "image_count": image_count.scalar_one(),
            "created_at": project.created_at.isoformat() if project.created_at else None,
        })
    return {"items": items}


class OrphanDelete(BaseModel):
    ids: List[str]


@router.post("/orphan-projects/delete")
async def delete_orphan_projects(body: OrphanDelete, admin: User = Depends(get_admin_user),
                                 db: AsyncSession = Depends(get_db)):
    """Delete the selected projects for good: database rows (images, annotations, jobs)
    and their folders on the disk. Only projects that really belong to nobody are allowed."""
    allowed = {p.id: p for p in await _orphan_projects(db)}
    deleted, failed = [], []
    for project_id in body.ids:
        project = allowed.get(project_id)
        if not project:
            failed.append({"id": project_id, "reason": "not an ownerless project"})
            continue
        await db.delete(project)    # cascades to images and annotations
        await db.commit()
        for base in (settings.upload_dir, settings.model_dir):
            if _PROJECT_ID.match(project_id):
                shutil.rmtree(Path(base) / project_id, ignore_errors=True)
        deleted.append(project_id)
    logger.info("Admin %s deleted %d ownerless project(s)", admin.email, len(deleted))
    return {"deleted": deleted, "failed": failed}


# ── Leftover data on the disk ──────────────────────────────────────

# Project folders are named with the project id (a UUID). Other folders in the
# models folder (downloaded base models such as sam2, tessdata) do not look like
# that, so they are never listed and never deleted.
_PROJECT_ID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

# kind -> folder that holds one sub-folder per project
_KINDS = {
    "images": lambda: Path(settings.upload_dir),
    "models": lambda: Path(settings.model_dir),
}


def _folder_size(path: Path) -> int:
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


async def _project_ids(db: AsyncSession) -> set:
    result = await db.execute(select(Project.id))
    return {str(row[0]) for row in result.all()}


def _safe_folder(kind: str, project_id: str) -> Path:
    """The folder, only if it is a plain folder directly inside the data folder."""
    if kind not in _KINDS:
        raise HTTPException(status_code=400, detail="Unknown kind")
    if not _PROJECT_ID.match(project_id or ""):
        raise HTTPException(status_code=400, detail="Bad id")
    base = _KINDS[kind]().resolve()
    folder = base / project_id
    if folder.is_symlink() or folder.resolve().parent != base:
        raise HTTPException(status_code=400, detail="Bad folder")
    return folder


@router.get("/leftovers")
async def list_leftovers(admin: User = Depends(get_admin_user), db: AsyncSession = Depends(get_db)):
    """Folders whose project is no longer in the database, biggest first."""
    in_use = await _project_ids(db)
    items = []
    for kind, base_of in _KINDS.items():
        base = base_of()
        if not base.is_dir():
            continue
        for folder in base.iterdir():
            if not folder.is_dir() or folder.is_symlink():
                continue
            if not _PROJECT_ID.match(folder.name) or folder.name in in_use:
                continue
            try:
                modified = datetime.fromtimestamp(folder.stat().st_mtime).isoformat(timespec="seconds")
            except OSError:
                modified = ""
            items.append({
                "kind": kind,
                "id": folder.name,
                "bytes": _folder_size(folder),
                "modified": modified,
            })
    items.sort(key=lambda i: i["bytes"], reverse=True)
    return {"items": items, "total_bytes": sum(i["bytes"] for i in items)}


class LeftoverRef(BaseModel):
    kind: str
    id: str


class LeftoverDelete(BaseModel):
    items: List[LeftoverRef]


@router.post("/leftovers/delete")
async def delete_leftovers(body: LeftoverDelete, admin: User = Depends(get_admin_user),
                           db: AsyncSession = Depends(get_db)):
    """Deletes the selected folders. Each one is checked again: a folder whose project
    is still in the database is refused, so a live project can never be deleted here."""
    in_use = await _project_ids(db)
    deleted, failed, freed = [], [], 0
    for ref in body.items:
        folder = _safe_folder(ref.kind, ref.id)
        if ref.id in in_use:
            failed.append({"kind": ref.kind, "id": ref.id, "reason": "project still exists"})
            continue
        if not folder.exists():
            continue
        size = _folder_size(folder)
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            failed.append({"kind": ref.kind, "id": ref.id, "reason": "could not delete everything (a file is open?)"})
        else:
            deleted.append({"kind": ref.kind, "id": ref.id})
            freed += size
    logger.info("Admin %s deleted %d leftover folder(s), freed %d bytes", admin.email, len(deleted), freed)
    return {"deleted": deleted, "failed": failed, "freed_bytes": freed}
