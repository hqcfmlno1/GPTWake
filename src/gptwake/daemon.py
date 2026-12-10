"""Background daemon process and local HTTP control API."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from gptwake.browser import (
    is_cdp_running,
    is_target_open,
    open_login_window,
    refresh_chatgpt_linked_status,
    relink_chatgpt_account,
)
from gptwake.config import (
    DEFAULT_THRESHOLD,
    get_default_session_url,
    get_log_file,
    get_pid_file,
    load_config,
    resolve_anchor_url,
    save_config,
    set_default_session_url,
    validate_anchor_url,
)
from gptwake.platform import get_platform
from gptwake.trigger import trigger_wake

logger = logging.getLogger("gptwake.daemon")


@dataclass
class DaemonState:
    """Shared runtime state exposed via /status."""

    port: int
    stop_event: threading.Event
    engine_state: str = "loading"
    engine_error: str | None = None
    last_wake_at: str | None = None
    server: uvicorn.Server | None = None
    engine: Any | None = None
    capture_stop: threading.Event = field(default_factory=threading.Event)
    capture_closed: threading.Event = field(default_factory=threading.Event)
    session_lock: threading.Lock = field(default_factory=threading.Lock)
    session_target: str | None = None
    session_port: int | None = None

    def __post_init__(self) -> None:
        self.capture_closed.set()


def configure_logging() -> None:
    """Configure rotating file logging in user_log_dir('gptwake')."""
    log_file = get_log_file()
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers if re-entered in tests.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    file_handler = RotatingFileHandler(
        log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


WEB_DIR = Path(__file__).parent / "web"


class AnchorPayload(BaseModel):
    url: str


class AutostartPayload(BaseModel):
    enabled: bool


class ThresholdPayload(BaseModel):
    threshold: float
    use_default: bool = False


def _safe_autostart_enabled() -> bool:
    try:
        return get_platform().is_autostart_enabled()
    except PermissionError:
        return False


def create_app(state: DaemonState) -> FastAPI:
    """Create the local FastAPI control server."""
    app = FastAPI(title="GPTWake Daemon", docs_url=None, redoc_url=None)

    @app.get("/")
    def get_index() -> FileResponse:
        index_file = WEB_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Web UI index.html not found.")
        return FileResponse(index_file, media_type="text/html; charset=utf-8")

    @app.get("/status")
    def get_status() -> dict:
        cfg = load_config()
        return {
            "status": "running",
            "pid": os.getpid(),
            "port": state.port,
            "anchor": cfg.anchor,
            "resolved_anchor": resolve_anchor_url(cfg.anchor),
            "engine_state": state.engine_state,
            "engine_error": state.engine_error,
            "last_wake_at": state.last_wake_at,
        }

    @app.get("/api/status")
    def get_api_status() -> dict:
        cfg = load_config()
        default_session = get_default_session_url()
        return {
            "status": "running",
            "pid": os.getpid(),
            "port": state.port,
            "cdp_port": cfg.cdp_port,
            "engine_state": state.engine_state,
            "engine_error": state.engine_error,
            "last_wake_at": state.last_wake_at,
            "anchor": cfg.anchor,
            "resolved_anchor": resolve_anchor_url(cfg.anchor),
            "default_session_url": default_session,
            "last_session_url": default_session,
            "threshold": cfg.threshold,
            "default_threshold": DEFAULT_THRESHOLD,
            "chatgpt_linked": refresh_chatgpt_linked_status(cfg.cdp_port),
            "autostart": _safe_autostart_enabled(),
            "browser_connected": is_cdp_running(cfg.cdp_port),
        }

    @app.post("/api/anchor")
    def post_api_anchor(payload: AnchorPayload) -> dict:
        try:
            validated = validate_anchor_url(payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cfg = load_config()
        cfg.anchor = validated
        save_config(cfg)
        return {
            "anchor": cfg.anchor,
            "resolved_anchor": resolve_anchor_url(cfg.anchor),
        }

    @app.post("/api/anchor/reset")
    def post_api_anchor_reset() -> dict:
        cfg = load_config()
        cfg.anchor = "default"
        save_config(cfg)
        set_default_session_url(None)
        return {
            "anchor": "default",
            "resolved_anchor": resolve_anchor_url("default"),
            "default_session_url": None,
            "last_session_url": None,
        }

    @app.post("/api/autostart")
    def post_api_autostart(payload: AutostartPayload) -> dict:
        platform = get_platform()
        if payload.enabled:
            platform.enable_autostart()
        else:
            platform.disable_autostart()
        return {"enabled": _safe_autostart_enabled()}

    @app.post("/api/threshold")
    def post_api_threshold(payload: ThresholdPayload) -> dict:
        value = DEFAULT_THRESHOLD if payload.use_default else float(payload.threshold)
        if not payload.use_default and not 0.10 <= value <= 0.99:
            raise HTTPException(
                status_code=400,
                detail="Threshold must be between 0.10 and 0.99.",
            )
        cfg = load_config()
        cfg.threshold = value
        cfg.threshold_override = not payload.use_default
        save_config(cfg)
        applied_live = False
        if state.engine is not None:
            state.engine.threshold = value
            applied_live = True
        logger.info("Updated wake threshold to %.4f (applied_live=%s)", value, applied_live)
        return {"threshold": cfg.threshold, "applied_live": applied_live}

    @app.post("/api/browser/login")
    def post_api_browser_login() -> dict:
        cfg = load_config()
        try:
            url = open_login_window(cfg.cdp_port)
        except Exception as exc:
            logger.exception("Failed to open browser login window")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"opened": True, "url": url}

    @app.post("/api/browser/relink")
    def post_api_browser_relink() -> dict:
        cfg = load_config()
        try:
            url = relink_chatgpt_account(cfg.cdp_port)
        except Exception as exc:
            logger.exception("Failed to relink ChatGPT account")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"relinked": True, "url": url}

    @app.post("/trigger")
    @app.post("/api/trigger")
    def post_trigger() -> dict:
        try:
            url = _start_session(state)
        except Exception as exc:
            logger.exception("Trigger failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"triggered": True, "url": url}

    @app.post("/stop")
    @app.post("/api/stop")
    def post_stop() -> dict:
        logger.info("Stop requested via HTTP API.")
        state.stop_event.set()
        state.capture_stop.set()
        if state.server is not None:
            state.server.should_exit = True
        return {"stopping": True}

    return app


def _start_session(state: DaemonState) -> str:
    """Stop capture, then launch one tracked ChatGPT session."""
    state.capture_stop.set()
    with state.session_lock:
        if state.session_target is not None:
            raise RuntimeError("A ChatGPT session is already open.")
        if not state.capture_closed.wait(timeout=5):
            state.capture_stop.clear()
            raise TimeoutError("Microphone did not stop before starting ChatGPT.")
        if state.stop_event.is_set():
            raise RuntimeError("The daemon is stopping.")
        state.engine_state = "opening"
        try:
            port = load_config().cdp_port
            url, target_id = trigger_wake(track_tab=True)
            state.session_target = target_id
            state.session_port = port
            state.last_wake_at = datetime.now(timezone.utc).isoformat()
            state.engine_state = "paused"
            return url
        except Exception:
            state.capture_stop.clear()
            state.engine_state = "listening"
            raise


def _engine_worker(state: DaemonState) -> None:
    """Pause capture during a session and start a fresh stream after its tab closes."""
    try:
        from gptwake.engine import WakeWordEngine

        cfg = load_config()
        engine = WakeWordEngine(
            model_path=cfg.model_path,
            threshold=cfg.threshold,
            cooldown_seconds=cfg.cooldown_seconds,
            cpu_threads=cfg.cpu_threads,
            input_device=cfg.input_device,
        )
        state.engine = engine
        unavailable_since = None
        while not state.stop_event.is_set():
            if state.capture_stop.is_set():
                with state.session_lock:
                    target, port = state.session_target, state.session_port
                if target is None:
                    state.stop_event.wait(0.1)
                    continue
                present = is_target_open(port, target)
                if present is None:
                    unavailable_since = unavailable_since or time.monotonic()
                    if time.monotonic() - unavailable_since < 3:
                        state.stop_event.wait(0.25)
                        continue
                    present = False
                else:
                    unavailable_since = None
                if not present:
                    with state.session_lock:
                        if state.session_target == target:
                            state.session_target = None
                            state.session_port = None
                            state.capture_stop.clear()
                    continue
                state.stop_event.wait(0.25)
                continue

            with state.session_lock:
                if state.capture_stop.is_set() or state.stop_event.is_set():
                    continue
                state.capture_closed.clear()
                state.engine_state = "listening"
            try:
                detected = engine.run_loop(state.capture_stop, lambda _score: True)
            finally:
                state.capture_closed.set()
            if detected and not state.stop_event.is_set():
                try:
                    _start_session(state)
                except Exception:
                    logger.exception("Failed to start ChatGPT session")
        state.engine_state = "stopped"
    except Exception as exc:
        logger.exception("Wake-word engine failed")
        state.engine_state = "error"
        state.engine_error = str(exc)
    finally:
        state.capture_closed.set()
        state.engine = None


def run_daemon(port: int | None = None) -> None:
    """Start the local HTTP API and background wake-word engine."""
    configure_logging()
    cfg = load_config()
    listen_port = port if port is not None else cfg.port

    pid_file = get_pid_file()
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    logger.info("Starting GPTWake daemon (pid=%d, port=%d)", os.getpid(), listen_port)

    stop_event = threading.Event()
    state = DaemonState(port=listen_port, stop_event=stop_event)
    app = create_app(state)

    uv_config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=listen_port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(uv_config)
    state.server = server

    worker = threading.Thread(
        target=_engine_worker, args=(state,), name="gptwake-engine", daemon=True
    )
    worker.start()

    try:
        server.run()
    finally:
        stop_event.set()
        state.capture_stop.set()
        if pid_file.is_file():
            try:
                if pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass
        logger.info("GPTWake daemon exited.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPTWake background daemon.")
    parser.add_argument("--port", type=int, default=None, help="Local HTTP API port.")
    args = parser.parse_args()
    run_daemon(port=args.port)


if __name__ == "__main__":
    main()
