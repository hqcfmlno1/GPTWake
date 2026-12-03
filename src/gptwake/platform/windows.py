"""Windows-specific daemon spawning and Registry Run autostart management."""

from __future__ import annotations

import ctypes
import os
import subprocess
import winreg
from pathlib import Path

from gptwake.platform.base import PlatformAdapter, resolve_gptwake_executable

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_REG_NAME = "GPTWake"
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259


class WindowsPlatformAdapter(PlatformAdapter):
    """Windows implementation using detached subprocesses and HKCU Run registry."""

    def spawn_daemon(self, cmd: list[str], log_file: Path) -> int:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        launch_cmd = list(cmd)
        if launch_cmd and launch_cmd[0].lower().endswith("python.exe"):
            pythonw = Path(launch_cmd[0]).with_name("pythonw.exe")
            if pythonw.is_file():
                launch_cmd[0] = str(pythonw)

        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE

        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        with log_file.open("a", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                launch_cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                creationflags=flags,
                startupinfo=startupinfo,
                close_fds=True,
            )
        return proc.pid

    def is_process_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid
        )
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

    def kill_process(self, pid: int) -> bool:
        if pid <= 0:
            return False
        result = subprocess.run(
            ["taskkill", "/PID", str(pid), "/F", "/T"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return True
        try:
            os.kill(pid, 9)
            return True
        except OSError:
            return False

    def enable_autostart(self) -> str:
        exe = resolve_gptwake_executable()
        command = f'{exe} start' if exe.startswith('"') else f'"{exe}" start'
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE
        ) as key:
            winreg.SetValueEx(key, APP_REG_NAME, 0, winreg.REG_SZ, command)
        return command

    def disable_autostart(self) -> None:
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE
            ) as key:
                winreg.DeleteValue(key, APP_REG_NAME)
        except FileNotFoundError:
            pass

    def is_autostart_enabled(self) -> bool:
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ
            ) as key:
                winreg.QueryValueEx(key, APP_REG_NAME)
                return True
        except FileNotFoundError:
            return False
