"""Linux-specific daemon spawning and XDG autostart management."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from gptwake.platform.base import PlatformAdapter, resolve_gptwake_executable

DESKTOP_FILE_NAME = "gptwake.desktop"


def _autostart_file() -> Path:
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return xdg_config / "autostart" / DESKTOP_FILE_NAME


class LinuxPlatformAdapter(PlatformAdapter):
    """Linux implementation using start_new_session=True and ~/.config/autostart."""

    def spawn_daemon(self, cmd: list[str], log_file: Path) -> int:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                start_new_session=True,
                close_fds=True,
            )
        return proc.pid

    def is_process_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def kill_process(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except OSError:
            return False

    def enable_autostart(self) -> str:
        exe = resolve_gptwake_executable()
        exec_line = f"{exe} start"
        desktop_file = _autostart_file()
        desktop_file.parent.mkdir(parents=True, exist_ok=True)
        content = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=GPTWake\n"
            "Comment=Local Hey GPT wake-word detector\n"
            f"Exec={exec_line}\n"
            "Terminal=false\n"
            "X-GNOME-Autostart-enabled=true\n"
        )
        desktop_file.write_text(content, encoding="utf-8")
        return str(desktop_file)

    def disable_autostart(self) -> None:
        desktop_file = _autostart_file()
        if desktop_file.is_file():
            desktop_file.unlink()

    def is_autostart_enabled(self) -> bool:
        return _autostart_file().is_file()
