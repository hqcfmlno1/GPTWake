"""Background daemon process and local HTTP control API."""

from __future__ import annotations

import argparse
import logging
import os
import threading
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
    open_login_window,
    refresh_chatgpt_linked_status,
    relink_chatgpt_account,
    voice_session_status,
)
from gptwake.config import (
    get_default_session_url,
    get_log_file,
    get_pid_file,
    load_config,
    resolve_anchor_url,
    save_config,
    set_default_session_url,
    validate_anchor_url,
)
from gptwake.model_release import DEFAULT_MODEL, MODELS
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
    active_model: str | None = None
    model_request: threading.Event = field(default_factory=threading.Event)
    engine_enabled: bool = True

    def __post_init__(self) -> None:
        self.capture_closed.set()
        if not self.engine_enabled:
            self.capture_stop.set()
            self.engine_state = "disabled"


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
    model: str | None = None


class ModelPayload(BaseModel):
    model: str


class EnginePayload(BaseModel):
    enabled: bool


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
            "engine_enabled": state.engine_enabled,
            "engine_error": state.engine_error,
            "last_wake_at": state.last_wake_at,
            "model": cfg.model,
            "active_model": state.active_model,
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
            "engine_enabled": state.engine_enabled,
            "engine_error": state.engine_error,
            "last_wake_at": state.last_wake_at,
            "model": cfg.model,
            "active_model": state.active_model,
            "anchor": cfg.anchor,
            "resolved_anchor": resolve_anchor_url(cfg.anchor),
            "default_session_url": default_session,
            "last_session_url": default_session,
            "threshold": cfg.threshold,
            "default_threshold": cfg.default_threshold,
            "models": [{"id": key, "label": bundle.label} for key, bundle in MODELS.items()],
            "chatgpt_linked": refresh_chatgpt_linked_status(cfg.cdp_port),
            "autostart": _safe_autostart_enabled(),
            "auto_end_voice": cfg.auto_end_voice,
            "browser_connected": is_cdp_running(cfg.cdp_port),
        }

    @app.post("/api/anchor")
    def post_api_anchor(payload: AnchorPayload) -> dict:
        try:
            validated = validate_anchor_url(payload.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with state.session_lock:
            cfg = load_config()
            cfg.anchor = validated
            save_config(cfg)
        return {
            "anchor": cfg.anchor,
            "resolved_anchor": resolve_anchor_url(cfg.anchor),
        }

    @app.post("/api/anchor/reset")
    def post_api_anchor_reset() -> dict:
        with state.session_lock:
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

    @app.post("/api/engine")
    def post_api_engine(payload: EnginePayload) -> dict:
        with state.session_lock:
            if payload.enabled != state.engine_enabled:
                state.engine_enabled = payload.enabled
                state.engine_error = None
                state.model_request.set()
                if not payload.enabled:
                    state.capture_stop.set()
                    state.engine_state = "disabled"
                else:
                    state.engine_state = "paused" if state.session_target else "loading"
            return {"enabled": state.engine_enabled, "engine_state": state.engine_state}

    @app.post("/api/voice/auto-end")
    def post_api_voice_auto_end(payload: EnginePayload) -> dict:
        with state.session_lock:
            cfg = load_config()
            cfg.auto_end_voice = payload.enabled
            save_config(cfg)
        return {"enabled": cfg.auto_end_voice}

    @app.post("/api/model")
    def post_api_model(payload: ModelPayload) -> dict:
        with state.session_lock:
            cfg = load_config()
            try:
                cfg.select_model(payload.model)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            save_config(cfg)
            state.engine_error = None
            if cfg.model != state.active_model:
                state.capture_stop.set()
            state.model_request.set()
            return {
                "model": cfg.model,
                "active_model": state.active_model,
                "deferred": state.session_target is not None and cfg.model != state.active_model,
            }

    @app.post("/api/threshold")
    def post_api_threshold(payload: ThresholdPayload) -> dict:
        with state.session_lock:
            cfg = load_config()
            if payload.model is not None and payload.model != cfg.model:
                raise HTTPException(
                    status_code=409, detail="The selected model changed. Try again."
                )
            value = cfg.default_threshold if payload.use_default else payload.threshold
            if not payload.use_default and not 0.10 <= value <= 0.99:
                raise HTTPException(
                    status_code=400,
                    detail="Threshold must be between 0.10 and 0.99.",
                )
            cfg.threshold = value
            cfg.threshold_override = not payload.use_default
            save_config(cfg)
            applied_live = state.engine is not None and state.active_model == cfg.model
            if applied_live:
                state.engine.threshold = value
        logger.info("Updated wake threshold to %.4f (applied_live=%s)", value, applied_live)
        return {"threshold": value, "applied_live": applied_live}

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


def _start_session(state: DaemonState, *, detected_by: str | None = None) -> str | None:
    """Stop capture, then launch one tracked ChatGPT session."""
    with state.session_lock:
        if detected_by is not None and (
            not state.engine_enabled
            or state.capture_stop.is_set()
            or load_config().model != detected_by
        ):
            return None
        if state.session_target is not None:
            raise RuntimeError("A ChatGPT session is already open.")
        state.capture_stop.set()
        if not state.capture_closed.wait(timeout=5):
            if state.engine_enabled:
                state.capture_stop.clear()
            raise TimeoutError("Microphone did not stop before starting ChatGPT.")
        if state.stop_event.is_set():
            raise RuntimeError("The daemon is stopping.")
        if state.engine_enabled:
            state.engine_state = "opening"
        try:
            port = load_config().cdp_port
            url, target_id = trigger_wake(track_tab=True)
            state.session_target = target_id
            state.session_port = port
            state.last_wake_at = datetime.now(timezone.utc).isoformat()
            if state.engine_enabled:
                state.engine_state = "paused"
            return url
        except Exception:
            if state.engine_enabled:
                state.capture_stop.clear()
                state.engine_state = "listening"
            raise


def _engine_worker(state: DaemonState) -> None:
    """Pause capture during Voice Mode and start a fresh stream when it ends."""
    try:
        inactive_checks = 0
        unknown_checks = 0
        while not state.stop_event.is_set():
            with state.session_lock:
                target, port = state.session_target, state.session_port

            if target is not None and port is not None:
                status = voice_session_status(port, target, auto_end=load_config().auto_end_voice)
                # Allow for a brief disappearance of the controls during a UI update.
                inactive_checks = inactive_checks + 1 if status == "inactive" else 0
                unknown_checks = unknown_checks + 1 if status == "unknown" else 0
                if status == "closed" or inactive_checks >= 2 or unknown_checks >= 8:
                    if unknown_checks >= 8:
                        logger.warning(
                            "Could not verify the ChatGPT Voice tab for %.1fs; "
                            "resuming wake detection.",
                            unknown_checks * 0.25,
                        )
                    with state.session_lock:
                        state.session_target = None
                        state.session_port = None
                    inactive_checks = 0
                    unknown_checks = 0
                else:
                    state.stop_event.wait(0.25)
                continue

            with state.session_lock:
                # A manual trigger may have opened a session since the status snapshot.
                if state.session_target is not None:
                    continue
                enabled = state.engine_enabled
                if not enabled:
                    state.engine = engine = None
                    state.active_model = None
                else:
                    cfg = load_config()
                    engine = state.engine
                    needs_model = engine is None or state.active_model != cfg.model
                    if needs_model:
                        state.model_request.clear()
                        state.engine_state = "loading"
                    else:
                        engine.threshold = cfg.threshold
                        state.capture_stop.clear()
                        if state.stop_event.is_set():
                            break
                        state.capture_closed.clear()
                        state.engine_state = "listening"

            if not enabled:
                state.stop_event.wait(0.25)
                continue

            if needs_model:
                try:
                    from gptwake.engine import WakeWordEngine

                    replacement = WakeWordEngine(
                        model=cfg.model,
                        model_path=cfg.model_path if cfg.model == DEFAULT_MODEL else None,
                        threshold=cfg.threshold,
                        cooldown_seconds=cfg.cooldown_seconds,
                        cpu_threads=cfg.cpu_threads,
                        input_device=cfg.input_device,
                    )
                except Exception as exc:
                    logger.exception("Could not load detection model %s", cfg.model)
                    with state.session_lock:
                        selected = load_config()
                        if state.engine_enabled and selected.model == cfg.model:
                            state.engine_error = f"{MODELS[cfg.model].label}: {exc}"
                            if state.active_model is not None:
                                selected.select_model(state.active_model)
                                save_config(selected)
                            else:
                                state.engine_state = "error"
                    if state.engine is None:
                        # Allow the user to select another model if startup failed.
                        while not state.stop_event.wait(0.25):
                            if (
                                not state.engine_enabled
                                or state.model_request.is_set()
                                or load_config().model != cfg.model
                            ):
                                break
                    continue
                with state.session_lock:
                    if (
                        state.engine_enabled
                        and load_config().model == cfg.model
                        and not state.stop_event.is_set()
                    ):
                        state.engine = replacement
                        state.active_model = cfg.model
                        state.engine_error = None
                        if state.session_target is not None:
                            state.engine_state = "paused"
                del replacement
                continue

            try:
                detected = engine.run_loop(state.capture_stop, lambda _score: True)
            finally:
                state.capture_closed.set()
            if detected and not state.stop_event.is_set():
                try:
                    _start_session(state, detected_by=cfg.model)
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
        state.active_model = None


def run_daemon(port: int | None = None, *, engine_enabled: bool = True) -> None:
    """Start the local HTTP API and background wake-word engine."""
    configure_logging()
    cfg = load_config()
    listen_port = port if port is not None else cfg.port

    pid_file = get_pid_file()
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    logger.info("Starting GPTWake daemon (pid=%d, port=%d)", os.getpid(), listen_port)

    stop_event = threading.Event()
    state = DaemonState(port=listen_port, stop_event=stop_event, engine_enabled=engine_enabled)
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
    parser.add_argument(
        "--no-engine", action="store_true", help="Start the API without listening for wake words."
    )
    args = parser.parse_args()
    run_daemon(port=args.port, engine_enabled=not args.no_engine)


if __name__ == "__main__":
    main()
