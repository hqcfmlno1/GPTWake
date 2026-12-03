"""OS-specific process and autostart integrations."""

from __future__ import annotations

import sys

from gptwake.platform.base import PlatformAdapter


def get_platform() -> PlatformAdapter:
    """Return the PlatformAdapter for the current operating system."""
    if sys.platform.startswith("win"):
        from gptwake.platform.windows import WindowsPlatformAdapter

        return WindowsPlatformAdapter()
    if sys.platform.startswith("linux"):
        from gptwake.platform.linux import LinuxPlatformAdapter

        return LinuxPlatformAdapter()
    raise NotImplementedError(f"Unsupported platform: {sys.platform}")
