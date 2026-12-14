"""Command-line interface entry point for GPTWake."""

from __future__ import annotations

import sys
import time
import webbrowser
from pathlib import Path

import httpx
import typer

from gptwake.config import (
    get_log_file,
    get_pid_file,
    load_config,
    resolve_anchor_url,
    save_config,
    set_last_session_url,
    validate_anchor_url,
)
from gptwake.model_release import MODELS
from gptwake.platform import get_platform
from gptwake.trigger import trigger_wake

app = typer.Typer(
    name="gptwake",
    help="GPTWake: Local Hey GPT wake-word detector.",
    no_args_is_help=True,
)
anchor_app = typer.Typer(
    help="Manage the target URL opened on wake-word detection.", no_args_is_help=True
)
autostart_app = typer.Typer(help="Manage automatic startup at OS login.", no_args_is_help=True)
threshold_app = typer.Typer(
    help="Manage wake-word detection sensitivity threshold.", no_args_is_help=True
)

model_app = typer.Typer(help="Choose the wake-word model.", no_args_is_help=True)

app.add_typer(model_app, name="model")
app.add_typer(anchor_app, name="anchor")
app.add_typer(autostart_app, name="autostart")
app.add_typer(threshold_app, name="threshold")


def _base_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _fetch_status(port: int, timeout: float = 0.8) -> dict | None:
    try:
        resp = httpx.get(f"{_base_url(port)}/status", timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
    except httpx.HTTPError:
        return None
    return None


def _read_pid() -> int | None:
    pid_file = get_pid_file()
    if not pid_file.is_file():
        return None
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _tail_log(log_file: Path, lines: int = 15) -> str:
    if not log_file.is_file():
        return ""
    try:
        content = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


@app.command()
def start() -> None:
    """Start the GPTWake background daemon and begin listening."""
    cfg = load_config()
    status = _ensure_daemon(cfg.port, listen=True)
    if not status.get("engine_enabled", True):
        if _update_settings(cfg.port, "engine", {"enabled": True}) is None:
            typer.echo("Error: GPTWake daemon stopped before detection could be enabled.", err=True)
            raise typer.Exit(code=1)
        typer.echo("Wake detection enabled.")


def _ensure_daemon(port: int, *, listen: bool) -> dict:
    status = _fetch_status(port)
    if status is not None:
        typer.echo(f"GPTWake is already running (PID {status.get('pid')}, port {port}).")
        return status

    platform = get_platform()
    stale_pid = _read_pid()
    if stale_pid is not None and not platform.is_process_alive(stale_pid):
        get_pid_file().unlink(missing_ok=True)

    log_file = get_log_file()
    cmd = [sys.executable, "-m", "gptwake.daemon", "--port", str(port)]
    if not listen:
        cmd.append("--no-engine")
    pid = platform.spawn_daemon(cmd, log_file)

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        status = _fetch_status(port, timeout=0.5)
        if status is not None:
            typer.echo(
                f"GPTWake daemon started (PID {status.get('pid', pid)}, port {port}).\n"
                f"Logs: {log_file}"
            )
            return status
        if not platform.is_process_alive(pid):
            typer.echo(
                f"Error: GPTWake daemon exited unexpectedly.\nSee log: {log_file}",
                err=True,
            )
            tail = _tail_log(log_file)
            if tail:
                typer.echo(f"\n--- Recent log ---\n{tail}", err=True)
            raise typer.Exit(code=1)
        time.sleep(0.2)

    typer.echo(
        f"Error: Timed out waiting for GPTWake daemon on port {port}.\nSee log: {log_file}",
        err=True,
    )
    raise typer.Exit(code=1)


@app.command()
def stop() -> None:
    """Stop the running GPTWake background daemon."""
    cfg = load_config()
    platform = get_platform()
    status = _fetch_status(cfg.port)
    pid = status.get("pid") if status else _read_pid()

    if status is not None:
        try:
            httpx.post(f"{_base_url(cfg.port)}/stop", timeout=2.0)
        except httpx.HTTPError:
            pass

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if _fetch_status(cfg.port, timeout=0.3) is None and (
                pid is None or not platform.is_process_alive(pid)
            ):
                get_pid_file().unlink(missing_ok=True)
                typer.echo("GPTWake daemon stopped.")
                return
            time.sleep(0.2)

    if pid is not None and platform.is_process_alive(pid):
        killed = platform.kill_process(pid)
        get_pid_file().unlink(missing_ok=True)
        if killed:
            typer.echo(f"GPTWake daemon killed (PID {pid}).")
            return
        typer.echo(f"Failed to stop GPTWake daemon (PID {pid}).", err=True)
        raise typer.Exit(code=1)

    get_pid_file().unlink(missing_ok=True)
    typer.echo("GPTWake daemon is not running.")


@app.command()
def status() -> None:
    """Show daemon status, current anchor URL, and autostart state."""
    cfg = load_config()
    platform = get_platform()
    remote = _fetch_status(cfg.port)
    try:
        autostart_str = "enabled" if platform.is_autostart_enabled() else "disabled"
    except PermissionError:
        autostart_str = "unknown (permission denied)"
    resolved = resolve_anchor_url(cfg.anchor)
    anchor_display = f"{cfg.anchor} ({resolved})" if cfg.anchor == "default" else cfg.anchor

    if remote is not None:
        typer.echo(f"Daemon:    running (PID {remote.get('pid')}, port {cfg.port})")
        typer.echo(f"Engine:    {remote.get('engine_state', 'unknown')}")
        if remote.get("engine_error"):
            typer.echo(f"Error:     {remote['engine_error']}")
    else:
        typer.echo("Daemon:    stopped")

    typer.echo(f"Anchor:    {anchor_display}")
    typer.echo(f"Threshold: {cfg.threshold:.4f}")
    typer.echo(f"Autostart: {autostart_str}")


@app.command()
def trigger() -> None:
    """Simulate a wake-word detection and activate ChatGPT Voice Mode."""
    cfg = load_config()
    try:
        resp = httpx.post(f"{_base_url(cfg.port)}/trigger", timeout=25.0)
        if resp.status_code == 200:
            url = resp.json().get("url", resolve_anchor_url(cfg.anchor))
            typer.echo(f"Triggered via daemon -> opened {url}")
            return
    except httpx.HTTPError:
        pass

    url = trigger_wake(cfg.anchor)
    typer.echo(f"Triggered directly -> opened {url}")


@anchor_app.command("set")
def anchor_set(url: str = typer.Argument(..., help="Target URL (http:// or https://).")) -> None:
    """Set and save the anchor URL in config.json."""
    try:
        validated = validate_anchor_url(url)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    cfg = load_config()
    cfg.anchor = validated
    save_config(cfg)
    typer.echo(f"Anchor set to: {validated}")


@anchor_app.command("show")
def anchor_show() -> None:
    """Display the currently configured anchor URL."""
    cfg = load_config()
    resolved = resolve_anchor_url(cfg.anchor)
    if cfg.anchor == "default":
        typer.echo(f"Anchor: default ({resolved})")
    else:
        typer.echo(f"Anchor: {cfg.anchor}")


@anchor_app.command("reset")
def anchor_reset() -> None:
    """Reset the anchor URL back to 'default' and clear the saved session URL."""
    cfg = load_config()
    cfg.anchor = "default"
    save_config(cfg)
    set_last_session_url(None)
    typer.echo(f"Anchor reset to: default ({resolve_anchor_url('default')})")


@autostart_app.command("enable")
def autostart_enable() -> None:
    """Enable automatic startup of GPTWake at login."""
    target = get_platform().enable_autostart()
    typer.echo(f"Autostart enabled: {target}")


@autostart_app.command("disable")
def autostart_disable() -> None:
    """Disable automatic startup of GPTWake at login."""
    get_platform().disable_autostart()
    typer.echo("Autostart disabled.")


@model_app.command("list")
def model_list() -> None:
    """List available models and show which one is selected."""
    selected = load_config().model
    for model, bundle in MODELS.items():
        suffix = " (selected)" if model == selected else ""
        typer.echo(f"{model}  {bundle.label}{suffix}")


@model_app.command("set")
def model_set(model: str) -> None:
    """Select a model by its ID from gptwake model list."""
    cfg = load_config()
    try:
        cfg.select_model(model)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    result = _update_settings(cfg.port, "model", {"model": model})
    if result is None:
        save_config(cfg)
    suffix = " Will load after ChatGPT Voice ends." if result and result["deferred"] else ""
    typer.echo(f"Selected {MODELS[model].label}.{suffix}")


def _update_settings(port: int, endpoint: str, data: dict) -> dict | None:
    """Update the running daemon, or return None if it is stopped."""
    try:
        resp = httpx.post(f"{_base_url(port)}/api/{endpoint}", json=data, timeout=10.0)
        resp.raise_for_status()
    except httpx.ConnectError:
        return None
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except ValueError:
            detail = str(exc)
        typer.echo(f"Could not update GPTWake settings. {detail}", err=True)
        raise typer.Exit(code=1) from exc
    except httpx.HTTPError as exc:
        typer.echo(f"Could not update GPTWake settings. {exc}", err=True)
        raise typer.Exit(code=1) from exc
    return resp.json()


@threshold_app.command("show")
def threshold_show() -> None:
    """Display the currently configured wake-word detection threshold."""
    cfg = load_config()
    typer.echo(f"Threshold: {cfg.threshold:.4f} (default: {cfg.default_threshold:.4f})")


@threshold_app.command("set")
def threshold_set(
    value: float = typer.Argument(..., help="Detection threshold between 0.10 and 0.99."),
) -> None:
    """Set and save the wake-word detection threshold (applies live if daemon is running)."""
    if not 0.10 <= value <= 0.99:
        typer.echo("Error: Threshold must be between 0.10 and 0.99.", err=True)
        raise typer.Exit(code=1)

    _apply_threshold(value, use_default=False)


def _apply_threshold(value: float | None, *, use_default: bool) -> None:
    cfg = load_config()
    value = cfg.default_threshold if value is None else value
    data = {"threshold": value, "use_default": use_default, "model": cfg.model}
    result = _update_settings(cfg.port, "threshold", data)
    if result is None:
        cfg.threshold = value
        cfg.threshold_override = not use_default
        save_config(cfg)
    else:
        value = result["threshold"]
    suffix = " (applied live to running daemon)" if result and result["applied_live"] else ""
    typer.echo(f"Threshold set to: {value:.4f}{suffix}")


@threshold_app.command("reset")
def threshold_reset() -> None:
    """Restore the selected model's calibrated threshold."""
    _apply_threshold(None, use_default=True)


@app.command()
def web() -> None:
    """Open the Web UI without enabling wake detection automatically."""
    cfg = load_config()
    _ensure_daemon(cfg.port, listen=False)
    url = f"{_base_url(cfg.port)}/"
    webbrowser.open(url, new=2)
    typer.echo(f"Opened Web UI: {url}")


if __name__ == "__main__":
    app()
