"""
auth.py  —  Authentication routes
POST /auth/register  →  create account, return token
POST /auth/login     →  email+password, return token
GET  /auth/me        →  validate token, return user
"""

import logging
import secrets
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from ..config import settings
from ..database import get_db
from ..models.user import User
from ..schemas.base import (
    UserCreate, UserLogin, UserResponse, TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["auth"])

# ── Config ─────────────────────────────────────────────────────────
# VAPT: the key comes from the SECRET_KEY setting, not from the code.
SECRET_KEY = settings.secret_key
if not SECRET_KEY:
    # Not set: use a random key so the app still starts. Everyone must log in again
    # after each restart, so set SECRET_KEY in .env.
    SECRET_KEY = secrets.token_urlsafe(48)
    logging.getLogger(__name__).warning("SECRET_KEY is not set - using a temporary random key")
ALGORITHM  = "HS256"
TOKEN_EXPIRE_DAYS = 30  # long-lived for convenience

pwd_ctx   = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")
bearer    = HTTPBearer(auto_error=False)

COOKIE_NAME = "access_token"


def set_login_cookie(response: Response, request: Request, token: str):
    """Put the login token in an httpOnly cookie (JavaScript cannot read it)."""
    # "Secure" only over https (nginx sends X-Forwarded-Proto); plain http dev must still work
    is_https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(
        COOKIE_NAME, token,
        max_age=TOKEN_EXPIRE_DAYS * 24 * 3600,
        httponly=True,
        secure=is_https,
        samesite="lax",
        path="/",
    )


# ── Helpers ────────────────────────────────────────────────────────
def hash_password(plain: str) -> str:
    return pwd_ctx.hash(plain)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_ctx.verify(plain, hashed)

def create_token(user_id: str, email: str) -> str:
    expire = datetime.utcnow() + timedelta(days=TOKEN_EXPIRE_DAYS)
    return jwt.encode(
        {"sub": user_id, "email": email, "exp": expire},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )

def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        return None


# ── Dependency: current user from Bearer token ─────────────────────
async def get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
    db: AsyncSession = Depends(get_db),
) -> User:
    if creds:
        token = creds.credentials              # Bearer header (scripts, other apps)
    else:
        token = request.cookies.get(COOKIE_NAME)   # browser cookie session
        if token and request.method not in ("GET", "HEAD", "OPTIONS"):
            # CSRF defence: a page on another site cannot add this header
            if request.headers.get("x-requested-with") != "XMLHttpRequest":
                raise HTTPException(status_code=403, detail="Missing X-Requested-With header")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    result = await db.execute(select(User).where(User.id == payload["sub"]))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="User not found")
    return user


async def get_admin_user(current_user: User = Depends(get_current_user)) -> User:
    """Only users with the 'admin' role may pass."""
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    return current_user


# ── Routes ─────────────────────────────────────────────────────────
@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(request: Request, response: Response, data: UserCreate, db: AsyncSession = Depends(get_db)):
    """Create a new account and return a JWT."""
    existing = await db.execute(
        select(User).where(User.email == data.email.lower().strip())
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Email already registered")

    user = User(
        email=data.email.lower().strip(),
        name=data.name.strip(),
        hashed_password=hash_password(data.password),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    token = create_token(user.id, user.email)
    if settings.auth_cookie_mode:
        set_login_cookie(response, request, token)
        token = ""   # not sent in the reply: the browser never sees it
    return TokenResponse(
        token=token,
        user=UserResponse(
            id=user.id,
            email=user.email,
            name=user.name,
            created_at=user.created_at,
            role=user.role or "user",
        ),
    )


@router.post("/login", response_model=TokenResponse)
async def login(request: Request, response: Response, data: UserLogin, db: AsyncSession = Depends(get_db)):
    """Authenticate with email + password, return a JWT."""
    result = await db.execute(
        select(User).where(User.email == data.email.lower().strip())
    )
    user = result.scalar_one_or_none()
    if not user or not verify_password(data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account disabled")

    token = create_token(user.id, user.email)
    if settings.auth_cookie_mode:
        set_login_cookie(response, request, token)
        token = ""   # not sent in the reply: the browser never sees it
    return TokenResponse(
        token=token,
        user=UserResponse(
            id=user.id,
            email=user.email,
            name=user.name,
            created_at=user.created_at,
            role=user.role or "user",
        ),
    )


@router.post("/logout")
async def logout(response: Response):
    """Clear the login cookie."""
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"status": "logged out"}


@router.get("/me", response_model=UserResponse)
async def me(current_user: User = Depends(get_current_user)):
    """Return the authenticated user's profile."""
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        name=current_user.name,
        created_at=current_user.created_at,
        role=current_user.role or "user",
    )
