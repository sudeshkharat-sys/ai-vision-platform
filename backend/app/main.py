import os
import sys
from pathlib import Path

from . import crash_logs
crash_logs.setup("backend")  # crash + RAM/GPU logs in logs/

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from .database import init_db, async_session
from .api import projects, images, annotations, pipeline, auth, videos, ocr, sequences, crop_cls, segments, testing, rectify, jobs, admin
from .config import settings
from .models.training_job import TrainingJob
from .models.video import Video
from sqlalchemy import select, update
from datetime import datetime


def _find_frontend_build() -> Path | None:
    """Locate the React build directory in both Docker and EXE modes."""
    candidates = [
        # EXE mode: PyInstaller extracts to _MEIPASS/frontend_build
        Path(getattr(sys, "_MEIPASS", "")) / "frontend_build",
        # Docker / dev: build is placed next to the backend package
        Path(__file__).parent.parent / "frontend" / "build",
    ]
    for p in candidates:
        if p.is_dir() and (p / "index.html").exists():
            return p
    return None


async def _purge_stale_tasks():
    """On startup: purge queued Celery tasks and mark all pending/started DB jobs as failed.

    Any tasks left in the broker from a previous session would otherwise run
    silently in the background with no way to track or cancel them from the UI.
    """
    from .tasks.celery_app import celery_app

    # If a Celery worker is alive (e.g. uvicorn --reload restarted only the backend),
    # leave everything alone: purging the broker / failing 'started' jobs here would
    # mark a training that is still running as failed and drop its queued work.
    try:
        if celery_app.control.inspect(timeout=1.5).ping():
            return
    except Exception:
        pass

    # 1. Purge all tasks waiting in the broker queue (not yet picked up by a worker)
    try:
        celery_app.control.purge()
    except Exception:
        pass

    # 2. Mark every non-terminal DB job as failed so the UI shows a clean slate
    try:
        async with async_session() as session:
            await session.execute(
                update(TrainingJob)
                .where(TrainingJob.status.in_(["pending", "started"]))
                .values(
                    status="failure",
                    finished_at=datetime.utcnow(),
                    result_meta={"error": "App restarted — task was purged"},
                )
            )
            # Videos left mid-rotate / mid-extract by a restart: their task was purged, so
            # nothing will ever finish them. Rotation never swaps the file until it is done,
            # so the original is intact ('uploaded'); an extraction keeps its frames ('stopped').
            await session.execute(update(Video).where(Video.status == "rotating").values(status="uploaded", task_id=None))
            await session.execute(update(Video).where(Video.status == "extracting").values(status="stopped", task_id=None))
            await session.commit()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await _purge_stale_tasks()
    yield

# VAPT: API docs (/docs, /openapi.json) are off unless ENABLE_API_DOCS=true
_docs_on = os.environ.get("ENABLE_API_DOCS", "false").lower() == "true"
app = FastAPI(
    title="AI Vision Platform",
    lifespan=lifespan,
    docs_url="/docs" if _docs_on else None,
    redoc_url=None,
    openapi_url="/openapi.json" if _docs_on else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,   # VAPT: not '*'
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.middleware("http")
async def uploads_revalidate(request, call_next):
    """Image files are rewritten in place (rotate, straighten), so browsers must
    revalidate them (ETag / Last-Modified -> cheap 304) instead of showing a
    stale cached copy next to labels that were already remapped."""
    response = await call_next(request)
    if request.url.path.startswith("/uploads/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.include_router(auth.router, prefix="/api/v1")
app.include_router(projects.router, prefix="/api/v1")
app.include_router(images.router, prefix="/api/v1")
app.include_router(annotations.router, prefix="/api/v1")
app.include_router(pipeline.router, prefix="/api/v1")
app.include_router(videos.router, prefix="/api/v1")
app.include_router(ocr.router, prefix="/api/v1")
app.include_router(sequences.router, prefix="/api/v1")
app.include_router(crop_cls.router, prefix="/api/v1")
app.include_router(segments.router, prefix="/api/v1")
app.include_router(testing.router, prefix="/api/v1")
app.include_router(rectify.router, prefix="/api/v1")
app.include_router(jobs.router, prefix="/api/v1")
app.include_router(admin.router, prefix="/api/v1")

app.mount("/uploads", StaticFiles(directory=str(settings.upload_dir)), name="uploads")


# In EXE mode (or when a frontend build is present) serve the React SPA.
# Docker mode: Nginx handles this — the mount is skipped when no build exists.
_frontend_dir = _find_frontend_build()
if os.environ.get("EXE_MODE") == "true" and _frontend_dir:
    # Serve React static assets (JS/CSS/images)
    app.mount("/static", StaticFiles(directory=str(_frontend_dir / "static")), name="react-static")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    # SPA catch-all: every non-API path returns index.html
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        # API docs paths must be a real 404 when docs are off
        if full_path.strip("/").lower() in {"docs", "redoc", "openapi.json"} and not _docs_on:
            raise HTTPException(status_code=404, detail="Not Found")
        # VAPT path traversal guard: "/%2fetc%2fpasswd" must not leave the build folder.
        # Only serve a real file if it is still inside the frontend build folder.
        file_path = (_frontend_dir / full_path).resolve()
        if file_path.is_relative_to(_frontend_dir.resolve()) and file_path.is_file():
            return FileResponse(str(file_path))
        # Anything else: index.html (React handles the route)
        return FileResponse(str(_frontend_dir / "index.html"))

else:
    @app.get("/health")
    async def health():
        return {"status": "ok"}
