"""Runtime configuration management via platformdirs."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

from platformdirs import user_cache_dir, user_config_dir, user_data_dir, user_log_dir

from gptwake.model_release import load_bundle

APP_NAME = "gptwake"
DEFAULT_ANCHOR_URL = "https://chatgpt.com"
DEFAULT_PORT = 8765
DEFAULT_CDP_PORT = 9222
DEFAULT_THRESHOLD = load_bundle()["threshold_probability"]
LEGACY_DEFAULT_THRESHOLD = 0.7811700052684897
DEFAULT_COOLDOWN_SECONDS = 5.0
DEFAULT_CPU_THREADS = 4


@dataclass
class GPTWakeConfig:
    """Persistent runtime configuration stored in user_config_dir."""

    anchor: str = "default"
    port: int = DEFAULT_PORT
    cdp_port: int = DEFAULT_CDP_PORT
    browser: str = "auto"
    model_path: str | None = None
    threshold: float = DEFAULT_THRESHOLD
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS
    cpu_threads: int = DEFAULT_CPU_THREADS
    input_device: int | str | None = None
    threshold_override: bool = False


def get_config_dir() -> Path:
    path = Path(user_config_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_file() -> Path:
    return get_config_dir() / "config.json"


def get_cache_dir() -> Path:
    path = Path(user_cache_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_log_dir() -> Path:
    path = Path(user_log_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_log_file() -> Path:
    return get_log_dir() / "gptwake.log"


def get_data_dir() -> Path:
    path = Path(user_data_dir(APP_NAME))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_pid_file() -> Path:
    return get_data_dir() / "gptwake.pid"


def get_browser_profile_dir() -> Path:
    path = get_data_dir() / "browser_profile"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_state_file() -> Path:
    return get_data_dir() / "state.json"


def validate_anchor_url(url: str) -> str:
    """Validate that an anchor URL is a well-formed http(s) URL."""
    cleaned = url.strip()
    if cleaned.lower() == "default":
        return "default"
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Invalid anchor URL '{url}'. Expected http:// or https:// URL (e.g. https://chatgpt.com)."
        )
    return cleaned


def resolve_anchor_url(anchor: str | None) -> str:
    """Resolve 'default' or empty anchor to DEFAULT_ANCHOR_URL."""
    if not anchor or anchor.strip().lower() == "default":
        return DEFAULT_ANCHOR_URL
    return anchor.strip()


def load_config() -> GPTWakeConfig:
    """Load config.json from user_config_dir, returning defaults if missing or invalid."""
    cfg_file = get_config_file()
    if not cfg_file.is_file():
        cfg = GPTWakeConfig()
        save_config(cfg)
        return cfg

    try:
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return GPTWakeConfig()

    if not isinstance(raw, dict):
        return GPTWakeConfig()

    defaults = asdict(GPTWakeConfig())
    filtered = {k: raw[k] for k in defaults if k in raw}
    threshold = raw.get("threshold")
    legacy_default = "threshold_override" not in raw and threshold == LEGACY_DEFAULT_THRESHOLD
    if threshold is None or legacy_default:
        filtered["threshold"] = DEFAULT_THRESHOLD
        filtered["threshold_override"] = False
    else:
        filtered["threshold_override"] = True
    return GPTWakeConfig(**filtered)


def save_config(cfg: GPTWakeConfig) -> Path:
    """Persist configuration to config.json."""
    cfg_file = get_config_file()
    payload = asdict(cfg)
    payload["threshold_override"] = cfg.threshold_override or cfg.threshold != DEFAULT_THRESHOLD
    if not payload["threshold_override"]:
        payload["threshold"] = None
    cfg_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return cfg_file


def load_state() -> dict:
    """Load runtime state from state.json in user_data_dir."""
    state_file = get_state_file()
    if not state_file.is_file():
        return {}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> Path:
    """Persist runtime state to state.json in user_data_dir."""
    state_file = get_state_file()
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state_file


def get_default_session_url() -> str | None:
    """Return the pinned default ChatGPT session URL (with fallback to legacy last_session_url)."""
    state = load_state()
    for key in ("default_session_url", "last_session_url"):
        url = state.get(key)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


def set_default_session_url(url: str | None) -> None:
    """Set or clear the pinned default_session_url in state.json."""
    state = load_state()
    state.pop("pending_default_session", None)
    if url:
        cleaned = url.strip()
        state["default_session_url"] = cleaned
        state["last_session_url"] = cleaned
    else:
        state.pop("default_session_url", None)
        state.pop("last_session_url", None)
    save_state(state)


def begin_default_session() -> str:
    """Mark the session whose conversation URL may be pinned."""
    state = load_state()
    pending = uuid.uuid4().hex
    state["pending_default_session"] = pending
    save_state(state)
    return pending


def pin_default_session(url: str, pending: str) -> bool:
    """Pin a URL only while the default session request remains current."""
    state = load_state()
    if state.get("pending_default_session") != pending or get_default_session_url() is not None:
        return False
    if load_config().anchor.strip().lower() != "default":
        return False
    set_default_session_url(url)
    return True


def get_last_session_url() -> str | None:
    """Backward-compatible alias for get_default_session_url()."""
    return get_default_session_url()


def set_last_session_url(url: str | None) -> None:
    """Backward-compatible alias for set_default_session_url()."""
    set_default_session_url(url)


def is_chatgpt_linked() -> bool:
    """Return True if state.json records an active linked ChatGPT account."""
    return bool(load_state().get("chatgpt_linked", False))


def set_chatgpt_linked(linked: bool) -> None:
    """Persist chatgpt_linked flag in state.json."""
    state = load_state()
    state["chatgpt_linked"] = bool(linked)
    save_state(state)
