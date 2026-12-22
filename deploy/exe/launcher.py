"""
AI Vision Platform — Windows EXE Launcher
==========================================
Starts all required services in order:
  1. Verify CUDA / GPU
  2. Embedded PostgreSQL
  3. Embedded Redis
  4. FastAPI backend  (serves React frontend in EXE mode)
  5. Celery worker

Run directly:   python launcher.py
Compiled EXE:   aivision.exe  (PyInstaller --onedir build)

Configuration is read from  aivision.cfg  next to the launcher (created on
first run with sensible defaults).  Edit the file to change ports or
credentials.
"""

from __future__ import annotations

import configparser
import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve base directory
# When compiled by PyInstaller the exe lives inside the dist/ directory.
# We keep all runtime data (DB, uploads, logs) in a sibling "data" tree so
# that reinstalling the app does not wipe user data.
# ---------------------------------------------------------------------------
if hasattr(sys, "_MEIPASS"):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).parent

# Add local services package to path when running as plain Python script
sys.path.insert(0, str(Path(__file__).parent))

from services.postgres import PostgresManager
from services.redis_mgr import RedisManager
from services.celery_worker import CeleryWorker
import services.backend_svc as backend_svc
import cuda_check

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CFG_FILE = BASE_DIR / "aivision.cfg"

DEFAULTS = {
    "postgres_port": "5442",
    "redis_port": "6389",
    "api_port": "8005",
    "db_name": "ai_vision",
    "db_user": "aivision",
    "db_password": "aivision_local_pass",
    "open_browser": "true",
    "skip_cuda_check": "false",
}


def load_config() -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    cfg["aivision"] = DEFAULTS
    if CFG_FILE.exists():
        cfg.read(CFG_FILE)
        # Move ports written by older builds to the new, separate defaults
        old = {"postgres_port": {"5433", "5432"}, "redis_port": {"6380", "6379"},
               "api_port": {"8001", "8000"}}
        changed = False
        for key, olds in old.items():
            if cfg["aivision"].get(key) in olds:
                cfg["aivision"][key] = DEFAULTS[key]
                changed = True
        if changed:
            with open(CFG_FILE, "w") as f:
                cfg.write(f)
    else:
        with open(CFG_FILE, "w") as f:
            cfg.write(f)
        print(f"[config] Created default config at {CFG_FILE}")
    return cfg


# ---------------------------------------------------------------------------
# Port check
# ---------------------------------------------------------------------------
def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def assert_port_free(port: int, service: str) -> None:
    if port_in_use(port):
        print(f"\n[ERROR] Port {port} is already in use — cannot start {service}.")
        print(f"        Close whatever is using port {port} and try again.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Wait for backend health
# ---------------------------------------------------------------------------
def wait_for_backend(port: int, timeout: int = 120) -> bool:
    import urllib.request
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(2)
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _other_aivision_pids():
    """PIDs of other running aivision.exe processes (leftover workers from a window that was closed)."""
    if os.name != "nt":
        return []
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq aivision.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    mine = {os.getpid(), os.getppid()}
    pids = []
    for line in out.splitlines():
        parts = [x.strip('"') for x in line.split('","')]
        if len(parts) > 1 and parts[0].lower().startswith("aivision") and parts[1].isdigit():
            if int(parts[1]) not in mine:
                pids.append(int(parts[1]))
    return pids


def stop_leftover_instances() -> None:
    """Closing the window can leave an old Celery worker running. Two workers take jobs
    at the same time and share the GPU, so offer to stop them before starting."""
    pids = _other_aivision_pids()
    if not pids:
        return
    print(f"\n[WARNING] Another AI Vision program is still running (process ids: {', '.join(map(str, pids))}).")
    print("          It is probably a worker left over from a window that was closed.")
    print("          Two of them at once slow training down and can take your jobs.")
    while True:
        try:
            choice = input("  1 = stop the old one and continue, 2 = quit  [1/2]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNo answer - quitting.")
            sys.exit(1)
        if choice == "1":
            for pid in pids:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            time.sleep(2)
            print("[cleanup] Old processes stopped.")
            return
        if choice == "2":
            sys.exit(0)


def main() -> None:
    print("=" * 60)
    print("  AI Vision Platform — Starting up")
    print("=" * 60)

    cfg = load_config()
    c = cfg["aivision"]

    pg_port = int(c["postgres_port"])
    redis_port = int(c["redis_port"])
    api_port = int(c["api_port"])
    db_name = c["db_name"]
    db_user = c["db_user"]
    db_password = c["db_password"]
    open_browser = c.getboolean("open_browser", fallback=True)
    skip_cuda = c.getboolean("skip_cuda_check", fallback=False)

    # ------------------------------------------------------------------
    # Step 1 — CUDA verification
    # ------------------------------------------------------------------
    stop_leftover_instances()
    print("\n[Step 1/5] Verifying CUDA / GPU...")
    cpu_only = bool(skip_cuda)      # skip_cuda_check=true in the config also means "no GPU needed"
    if skip_cuda:
        print("[cuda] Skipping CUDA check (skip_cuda_check=true in config).")
        cuda_status = None
    else:
        cuda_status = cuda_check.verify()
        cuda_status.print_report()
        if not cuda_status.gpu_ready:
            print("\n[WARNING] GPU acceleration is not available (the reasons are listed above).")
            print("          See CUDA_INSTALL_GUIDE.md for setup instructions.")
            while True:
                print("\n  What do you want to do?")
                print("    1 = check the GPU again")
                print("    2 = continue on the CPU only (training will be very slow)")
                print("    3 = quit (fix the GPU first)")
                try:
                    choice = input("  Type 1, 2 or 3 and press Enter: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nNo answer - quitting. Start the exe again from PowerShell.")
                    sys.exit(1)
                if choice == "1":
                    cuda_status = cuda_check.verify()
                    cuda_status.print_report()
                    if cuda_status.gpu_ready:
                        break
                elif choice == "2":
                    cpu_only = True
                    print("[cuda] Continuing on the CPU only, as you chose.")
                    break
                elif choice == "3":
                    print("Quitting.")
                    sys.exit(0)

    # Training refuses to run on the CPU unless the user chose CPU-only above
    os.environ["AIV_REQUIRE_GPU"] = "0" if cpu_only else "1"

    # ------------------------------------------------------------------
    # Step 2 — PostgreSQL
    # ------------------------------------------------------------------
    print("\n[Step 2/5] Starting PostgreSQL...")
    assert_port_free(pg_port, "PostgreSQL")

    pg = PostgresManager(BASE_DIR, db_name, db_user, db_password, pg_port)
    if not pg.is_initialized():
        pg.initialize()
    pg.start()
    pg.create_db()

    # ------------------------------------------------------------------
    # Step 3 — Redis
    # ------------------------------------------------------------------
    print("\n[Step 3/5] Starting Redis...")
    assert_port_free(redis_port, "Redis")

    redis = RedisManager(BASE_DIR, redis_port)
    redis.start()

    # ------------------------------------------------------------------
    # Step 4 — Backend environment + Uvicorn
    # ------------------------------------------------------------------
    print("\n[Step 4/5] Starting FastAPI backend...")
    assert_port_free(api_port, "Backend API")

    backend_svc.configure_env(BASE_DIR, db_user, db_password, db_name, pg_port, redis_port)
    uvicorn_thread = backend_svc.start(host="127.0.0.1", port=api_port)

    print("[backend] Waiting for health check...")
    if not wait_for_backend(api_port):
        print("[ERROR] Backend did not become healthy within 120 s. Check logs/.")
        _shutdown(pg, redis, None)
        sys.exit(1)
    print("[backend] Ready.")

    # ------------------------------------------------------------------
    # Step 5 — Celery worker
    # ------------------------------------------------------------------
    print("\n[Step 5/5] Starting Celery worker...")
    celery = CeleryWorker()
    celery.start()

    # Log RAM/GPU/disk + whether postgres/redis/celery are still alive (logs/resources.log)
    from app import crash_logs
    crash_logs.start_resource_monitor(
        crash_logs.get_log_dir(), BASE_DIR / "data",
        get_processes=lambda: {"redis": redis.process,
                               "celery": celery.process},
    )

    # Let the web page restart the worker (the "Restart worker" button in its Jobs window)
    from app import worker_control

    def _restart_worker():
        import redis as redis_lib
        celery.stop()
        _clear_running(redis_lib.from_url(f"redis://127.0.0.1:{redis_port}/1", socket_connect_timeout=2))
        celery.start()

    worker_control.restart_worker = _restart_worker

    # ------------------------------------------------------------------
    # All services up
    # ------------------------------------------------------------------
    app_url = f"http://127.0.0.1:{api_port}"
    print("\n" + "=" * 60)
    print("  AI Vision Platform is RUNNING")
    print(f"  Open your browser at: {app_url}")
    print("  Press Ctrl+C to stop all services and exit.")
    print("=" * 60 + "\n")

    # Show training / worker / backend log lines in this window too, so you can
    # watch progress here (they are also saved in the logs folder).
    # The worker's celery.log lives in data\logs, the other logs in logs.
    _tail_logs([BASE_DIR / "logs", BASE_DIR / "data" / "logs"])
    print(f"[logs] Service logs ({BASE_DIR / 'logs'} and {BASE_DIR / 'data' / 'logs'}) are shown below.")
    print("[logs] Lines with !! are errors.  Type a command here:  jobs | stop <id> | kill | purge | help\n")
    _start_console_commands(redis_port, celery)

    if open_browser:
        webbrowser.open(app_url)

    # ------------------------------------------------------------------
    # Graceful shutdown on Ctrl+C / SIGTERM
    # ------------------------------------------------------------------
    def _on_signal(sig, frame):
        print("\n[launcher] Shutdown signal received.")
        _shutdown(pg, redis, celery)
        sys.exit(0)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    # Keep the main thread alive
    while True:
        time.sleep(1)
        if not uvicorn_thread.is_alive():
            print("[ERROR] Uvicorn thread exited unexpectedly. Shutting down.")
            _shutdown(pg, redis, celery)
            sys.exit(1)


def _shutdown(pg: PostgresManager, redis: RedisManager, celery: CeleryWorker | None) -> None:
    print("[launcher] Stopping services...")
    if celery:
        try:
            celery.stop()
        except Exception as e:
            print(f"[celery] Stop error: {e}")
    try:
        redis.stop()
    except Exception as e:
        print(f"[redis] Stop error: {e}")
    try:
        pg.stop()
    except Exception as e:
        print(f"[postgres] Stop error: {e}")
    print("[launcher] All services stopped. Goodbye.")


def _tail_logs(log_dirs) -> None:
    """Show every *.log file of the given folders in this console, each line prefixed with its file name."""
    import threading
    pos: dict = {}

    def loop():
        while True:
            try:
                for f in [f for d in log_dirs for f in d.glob("*.log")]:
                    # console_*.log is a copy of this window. Printing it here would
                    # write it into itself again and again and fill the disk.
                    if f.name.startswith("console_"):
                        continue
                    size = f.stat().st_size
                    start = pos.get(f, max(0, size - 2000))   # first time: only the recent end
                    if size < start:
                        start = 0                              # file was restarted
                    if size > start:
                        with open(f, "rb") as fh:
                            fh.seek(start)
                            data = fh.read().decode("utf-8", "replace")
                        for line in data.splitlines():
                            # "!!" makes a failed job easy to spot in a busy window
                            bad = any(w in line for w in
                                      ("Traceback", "ERROR", "raised unexpected", "Task handler raised"))
                            print(f"[{f.stem}] {'!! ' if bad else ''}{line}", flush=True)
                    pos[f] = size
            except Exception:
                pass
            time.sleep(1)

    threading.Thread(target=loop, daemon=True).start()


def _job_info(raw):
    """(task id, short task name) from one stored Celery message."""
    import json
    try:
        data = json.loads(raw)
        if isinstance(data, list):          # jobs in "unacked" are stored as [message, ...]
            data = data[0]
        headers = data.get("headers", {})
        return headers.get("id", "?"), str(headers.get("task", "?")).split(".")[-1]
    except Exception:
        return "?", "?"


def _list_jobs(broker) -> None:
    """Print the job the worker is running now and the jobs waiting behind it."""
    running = [_job_info(v) for v in broker.hvals("unacked")]
    waiting = [_job_info(v) for v in broker.lrange("celery", 0, -1)]
    print("\n  RUNNING now (the worker is busy with this):")
    for task_id, name in running:
        print(f"    {task_id}  {name}")
    if not running:
        print("    (nothing)")
    print("  WAITING (queued behind it):")
    for task_id, name in waiting:
        print(f"    {task_id}  {name}")
    if not waiting:
        print("    (nothing)")
    print()


def _stop_job(broker, flags, task_id: str) -> None:
    """Stop one job. A waiting job is removed. A running job is asked to stop
    (it stops at its next check); use 'kill' if it does not."""
    removed = False
    for raw in broker.lrange("celery", 0, -1):
        if _job_info(raw)[0] == task_id:
            broker.lrem("celery", 0, raw)
            removed = True
    flags.setex(f"stop_training:{task_id}", 300, "1")
    if removed:
        print(f"  Removed {task_id} from the waiting list.")
    else:
        print(f"  Asked {task_id} to stop. If it keeps running, type: kill")


def _clear_running(broker) -> None:
    """Forget the running job so Redis does not hand it to the worker again."""
    broker.delete("unacked", "unacked_index")


def _start_console_commands(redis_port: int, celery: CeleryWorker) -> None:
    """Type commands in this window: jobs, stop <id>, kill, purge, help."""
    import threading
    import redis as redis_lib

    def loop():
        base = f"redis://127.0.0.1:{redis_port}"
        broker = redis_lib.from_url(base + "/1", socket_connect_timeout=2)   # Celery queue
        flags = redis_lib.from_url(base + "/0", socket_connect_timeout=2)    # stop flags
        while True:
            try:
                line = input().strip()
            except (EOFError, OSError):
                return                                   # no keyboard attached
            if not line:
                continue
            command, _, argument = line.partition(" ")
            try:
                if command == "jobs":
                    _list_jobs(broker)
                elif command == "stop" and argument:
                    _stop_job(broker, flags, argument.strip())
                elif command == "kill":
                    print("  Stopping the worker and its running job...")
                    celery.stop()
                    _clear_running(broker)
                    celery.start()
                    print("  Worker restarted. (In the web page, press Stop on that job to clear it.)")
                elif command == "purge":
                    broker.delete("celery")
                    print("  Waiting list cleared.")
                else:
                    print("  Commands:  jobs   |   stop <id>   |   kill   |   purge")
                    print("    jobs   show the running job and the waiting jobs")
                    print("    stop   stop one job (waiting: removed, running: asked to stop)")
                    print("    kill   restart the worker (use when a job is stuck)")
                    print("    purge  remove all waiting jobs")
            except Exception as e:
                print(f"  Command failed: {e}")

    threading.Thread(target=loop, daemon=True).start()


def run_celery_worker() -> None:
    """Worker mode: the frozen exe re-invokes itself with --celery-worker."""
    import multiprocessing
    multiprocessing.freeze_support()
    backend_path = str(Path(sys._MEIPASS) / "backend") if hasattr(sys, "_MEIPASS") \
        else str(Path(__file__).parent.parent.parent / "backend")
    if backend_path not in sys.path:
        sys.path.insert(0, backend_path)
    os.chdir(backend_path)
    from app.tasks.celery_app import celery_app
    celery_app.worker_main(
        ["worker", "--loglevel=info", "--pool=solo", "-Q", "celery", "-n", "exe@%h"]
    )


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    if "--celery-worker" in sys.argv:
        run_celery_worker()
    else:
        _log = BASE_DIR / "logs"
        _log.mkdir(parents=True, exist_ok=True)
        try:
            main()
        except SystemExit as e:
            if e.code not in (0, None):
                print(f"\n[launcher] Exited with code {e.code}. Scroll up for the reason.")
                input("Press Enter to close this window...")
            raise
        except BaseException:
            import traceback
            tb = traceback.format_exc()
            print("\n[launcher] CRASH:\n" + tb)
            with open(_log / "launcher_crash.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + tb + "\n")
            print(f"Saved to {_log / 'launcher_crash.log'}")
            input("Press Enter to close this window...")
            sys.exit(1)
