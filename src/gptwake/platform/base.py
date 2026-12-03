"""Base interface for OS-specific daemon spawning and autostart management."""

from __future__ import annotations

import shutil
import sys
from abc import ABC, abstractmethod
from pathlib import Path


def resolve_gptwake_executable() -> str:
    """Return the path to the current gptwake CLI executable, or python -m fallback."""
    scripts_dir = Path(sys.executable).parent
    for candidate in ("gptwake.exe", "gptwake"):
        exe = scripts_dir / candidate
        if exe.is_file():
            return str(exe)

    found = shutil.which("gptwake")
    if found:
        return found

    return f'"{sys.executable}" -m gptwake.cli'


class PlatformAdapter(ABC):
    """OS abstraction for detached process management and login autostart."""

    @abstractmethod
    def spawn_daemon(self, cmd: list[str], log_file: Path) -> int:
        """Spawn a detached background process and return its PID."""

    @abstractmethod
    def is_process_alive(self, pid: int) -> bool:
        """Return True if a process with the given PID is currently running."""

    @abstractmethod
    def kill_process(self, pid: int) -> bool:
        """Terminate the process with the given PID; return True if terminated."""

    @abstractmethod
    def enable_autostart(self) -> str:
        """Register gptwake to start automatically at login. Returns target/entry info."""

    @abstractmethod
    def disable_autostart(self) -> None:
        """Remove gptwake from login autostart."""

    @abstractmethod
    def is_autostart_enabled(self) -> bool:
        """Return True if gptwake login autostart is currently enabled."""
