"""Wake-word trigger handler (Phase 2: CDP browser automation + ChatGPT Voice Mode)."""

from __future__ import annotations

import logging

from gptwake.browser import activate_voice_session
from gptwake.config import load_config

logger = logging.getLogger(__name__)


def trigger_wake(anchor: str | None = None, *, track_tab: bool = False) -> str | tuple[str, str]:
    """Open/focus ChatGPT in the dedicated CDP browser and activate Voice Mode."""
    cfg = load_config()
    effective_anchor = cfg.anchor if anchor is None else anchor
    url = activate_voice_session(
        anchor=effective_anchor, cdp_port=cfg.cdp_port, track_tab=track_tab
    )
    logger.info("Wake triggered -> active session %s", url)
    return url
