"""
jobs.py
~~~~~~~
Background jobs: what the worker is running now and what is waiting behind it,
with a Stop button for each. It reads Celery's own lists in Redis, so it also
shows jobs the project pages do not know about.

  GET  /queue/jobs                    running + waiting jobs
  POST /queue/jobs/{task_id}/stop     stop one job
  POST /queue/restart-worker          restart the worker (exe only)
"""
import logging

import base64
import json
import re
from datetime import datetime

import redis as redis_lib
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import worker_control
from ..api.auth import get_current_user
from ..config import settings
from ..database import get_db
from ..models.project import Project
from ..models.training_job import TrainingJob
from ..models.user import User
from ..tasks.celery_app import celery_app

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/queue", tags=["queue"])

QUEUE = "celery"      # the list of waiting jobs
RUNNING = "unacked"   # the jobs the worker has taken and not finished
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def read_message(raw) -> dict:
    """The id, task name and project id of one stored Celery message."""
    try:
        data = json.loads(raw)
        if isinstance(data, list):          # jobs in "unacked" are stored as [message, ...]
            data = data[0]
        headers = data.get("headers", {})
        project_id = None
        try:
            body = data.get("body", "")
            if data.get("properties", {}).get("body_encoding") == "base64":
                body = base64.b64decode(body).decode("utf-8")
            first_arg = json.loads(body)[0][0]
            if isinstance(first_arg, str) and UUID.fullmatch(first_arg):
                project_id = first_arg
        except Exception:
            found = UUID.search(str(headers.get("argsrepr", "")))
            project_id = found.group(0) if found else None
        return {"id": headers.get("id", "?"), "name": str(headers.get("task", "?")), "project_id": project_id}
    except Exception:
        return {"id": "?", "name": "?", "project_id": None}


def _broker():
    return redis_lib.from_url(settings.celery_broker_url, socket_connect_timeout=2)


def _read_queue():
    """(running jobs, waiting jobs) as lists of dicts."""
    broker = _broker()
    running = [read_message(v) for v in broker.hvals(RUNNING)]
    waiting = [read_message(v) for v in broker.lrange(QUEUE, 0, -1)]
    return running, waiting


async def _visible_jobs(jobs, user: User, db: AsyncSession):
    """Add project names and the start time; hide jobs of other people's projects."""
    project_ids = {j["project_id"] for j in jobs if j["project_id"]}
    projects = {}
    if project_ids:
        rows = await db.execute(select(Project.id, Project.name, Project.user_id).where(Project.id.in_(project_ids)))
        projects = {r.id: (r.name, r.user_id) for r in rows}
    shown = []
    for job in jobs:
        owner = projects.get(job["project_id"])
        if owner and owner[1] != user.id:
            continue
        job["project_name"] = owner[0] if owner else None
        shown.append(job)
    records = {}
    if shown:
        rows = await db.execute(select(TrainingJob.id, TrainingJob.created_at).where(
            TrainingJob.id.in_([j["id"] for j in shown])))
        records = {r.id: r.created_at for r in rows}
    for job in shown:
        created = records.get(job["id"])
        job["created_at"] = created.isoformat() + "Z" if created else None
    return shown


@router.get("/jobs")
async def list_jobs(current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        running, waiting = await run_in_threadpool(_read_queue)
    except Exception as e:
        logger.error("Cannot read the job queue: %s", e)
        raise HTTPException(status_code=503, detail="Cannot read the job queue")
    return {
        "running": await _visible_jobs(running, current_user, db),
        "waiting": await _visible_jobs(waiting, current_user, db),
        "can_restart_worker": worker_control.restart_worker is not None,
    }


@router.post("/jobs/{task_id}/stop")
async def stop_job(task_id: str, current_user: User = Depends(get_current_user),
                   db: AsyncSession = Depends(get_db)):
    """A waiting job is removed. A running job is asked to stop (it stops at its next check)."""
    record = await db.get(TrainingJob, task_id)
    running, waiting = await run_in_threadpool(_read_queue)
    queued = next((j for j in running + waiting if j["id"] == task_id), None)
    if queued is None and record is None:
        raise HTTPException(status_code=404, detail="That job is not in the queue any more.")

    project_id = queued["project_id"] if queued else record.project_id
    if project_id:
        project = await db.get(Project, project_id)
        if project and project.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Access denied")

    def work():
        broker = _broker()
        removed = False
        for raw in broker.lrange(QUEUE, 0, -1):                      # waiting job: take it out
            if read_message(raw)["id"] == task_id:
                broker.lrem(QUEUE, 0, raw)
                removed = True
        redis_lib.from_url(settings.redis_url, socket_connect_timeout=2).setex(
            f"stop_training:{task_id}", 300, "1")                    # running job: ask it to stop
        try:
            celery_app.control.revoke(task_id, terminate=False)
        except Exception:
            pass
        return removed

    removed = await run_in_threadpool(work)
    if record and record.status in ("pending", "started"):
        record.status = "failure"
        record.result_meta = {**(record.result_meta or {}), "error": "Stopped by user"}
        record.finished_at = datetime.utcnow()
        await db.commit()
    return {"task_id": task_id, "removed_from_waiting": removed}


@router.post("/restart-worker")
async def restart_worker(current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """Use when a job is stuck and Stop does nothing. The running job is lost."""
    if worker_control.restart_worker is None:
        raise HTTPException(status_code=501, detail="Restarting the worker only works in the exe. "
                                                    "Restart the worker process yourself.")
    running, _ = await run_in_threadpool(_read_queue)
    await run_in_threadpool(worker_control.restart_worker)
    for job in await _visible_jobs(running, current_user, db):       # clear them in the project pages
        record = await db.get(TrainingJob, job["id"])
        if record and record.status in ("pending", "started"):
            record.status = "failure"
            record.result_meta = {**(record.result_meta or {}), "error": "Worker restarted by user"}
            record.finished_at = datetime.utcnow()
    await db.commit()
    return {"status": "restarted"}
