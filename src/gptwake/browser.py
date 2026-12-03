"""Browser & Chrome DevTools Protocol (CDP) automation for ChatGPT Voice Mode."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from gptwake.config import (
    DEFAULT_ANCHOR_URL,
    get_browser_profile_dir,
    get_default_session_url,
    is_chatgpt_linked,
    load_config,
    resolve_anchor_url,
    set_chatgpt_linked,
    set_default_session_url,
)

logger = logging.getLogger("gptwake.browser")

_BROWSER_LOCK = threading.Lock()
_LAST_COOKIE_CHECK_AT = 0.0
_COOKIE_CHECK_INTERVAL_SECONDS = 5.0

VOICE_ACTIVE_SELECTORS: tuple[str, ...] = (
    'button[aria-label="End Voice"]',
    'button[aria-label="Turn off microphone"]',
    'button[aria-label="Turn on microphone"]',
    '[data-testid="stop-voice-button"]',
    '[data-testid="close-voice-mode-button"]',
    'button[aria-label*="End voice" i]',
    'button[aria-label*="Stop voice" i]',
    'button[aria-label*="Close voice" i]',
    'button[aria-label*="Kết thúc chế độ giọng nói" i]',
    'button[aria-label*="Tắt chế độ giọng nói" i]',
    'button[aria-label*="Thoát chế độ giọng nói" i]',
)

VOICE_START_SELECTORS: tuple[str, ...] = (
    'button[aria-label="Start Voice"]',
    '[data-testid="composer-speech-button"]',
    'button[aria-label*="Start voice" i]',
    'button[aria-label*="Use voice" i]',
    'button[aria-label*="giọng nói" i]',
    'button[aria-label*="thoại" i]',
)

VOICE_ACTIVE_COMBINED = ", ".join(VOICE_ACTIVE_SELECTORS)
VOICE_START_COMBINED = ", ".join(VOICE_START_SELECTORS)


def _detect_os_default_browser() -> str | None:
    """Detect the OS default browser ('edge', 'chrome', 'chromium', or None)."""
    if sys.platform.startswith("win"):
        try:
            import winreg

            reg_paths = (
                r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoiceLatest\ProgId",
                r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice",
                r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoiceLatest\ProgId",
                r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\http\UserChoice",
            )
            for reg_path in reg_paths:
                try:
                    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path) as key:
                        prog_id, _ = winreg.QueryValueEx(key, "ProgId")
                    prog_lower = str(prog_id).lower()
                    if "msedge" in prog_lower:
                        return "edge"
                    if "chrome" in prog_lower:
                        return "chrome"
                except OSError:
                    continue
        except Exception:
            pass

        try:
            import ctypes

            shlwapi = ctypes.windll.shlwapi
            buf = ctypes.create_unicode_buffer(1024)
            size = ctypes.c_uint(len(buf))
            # ASSOCSTR_EXECUTABLE = 2
            hr = shlwapi.AssocQueryStringW(0, 2, "https", "open", buf, ctypes.byref(size))
            if hr == 0 and buf.value:
                exe_lower = buf.value.lower()
                if "msedge" in exe_lower:
                    return "edge"
                if "chrome" in exe_lower:
                    return "chrome"
        except Exception:
            pass
        return None

    try:
        res = subprocess.run(
            ["xdg-settings", "get", "default-web-browser"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        out = res.stdout.strip().lower()
        if "edge" in out:
            return "edge"
        if "chrome" in out:
            return "chrome"
        if "chromium" in out:
            return "chromium"
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _find_windows_browser(order: tuple[str, ...]) -> str | None:
    env_dirs = [
        os.environ.get("PROGRAMFILES", ""),
        os.environ.get("PROGRAMFILES(X86)", ""),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    paths_by_kind = {
        "chrome": (Path("Google/Chrome/Application/chrome.exe"), "chrome"),
        "edge": (Path("Microsoft/Edge/Application/msedge.exe"), "msedge"),
    }
    for kind in order:
        if kind not in paths_by_kind:
            continue
        rel_path, exe_name = paths_by_kind[kind]
        for base in env_dirs:
            if not base:
                continue
            candidate = Path(base) / rel_path
            if candidate.is_file():
                return str(candidate)
        found = shutil.which(exe_name)
        if found:
            return found
    return None


def _find_linux_browser(order: tuple[str, ...]) -> str | None:
    cmds_by_kind = {
        "chrome": ("google-chrome",),
        "chromium": ("chromium", "chromium-browser"),
        "edge": ("microsoft-edge",),
    }
    fallbacks_by_kind = {
        "chrome": ("/usr/bin/google-chrome",),
        "chromium": ("/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium"),
        "edge": ("/usr/bin/microsoft-edge",),
    }
    for kind in order:
        for cmd in cmds_by_kind.get(kind, ()):
            found = shutil.which(cmd)
            if found:
                return found
        for path in fallbacks_by_kind.get(kind, ()):
            if Path(path).is_file():
                return path
    return None


def find_browser_executable(browser_pref: str | None = None) -> str:
    """Locate an installed Chromium browser, respecting config or OS default browser."""
    pref = (browser_pref if browser_pref is not None else load_config().browser).strip().lower()
    if pref == "auto" or pref not in {"chrome", "edge", "chromium"}:
        detected = _detect_os_default_browser()
        pref = detected if detected else "chrome"

    if sys.platform.startswith("win"):
        order = ("edge", "chrome") if pref == "edge" else ("chrome", "edge")
        found = _find_windows_browser(order)
    else:
        if pref == "edge":
            order = ("edge", "chrome", "chromium")
        elif pref == "chromium":
            order = ("chromium", "chrome", "edge")
        else:
            order = ("chrome", "chromium", "edge")
        found = _find_linux_browser(order)

    if found:
        return found

    raise FileNotFoundError(
        "No supported Chromium browser (Chrome or Edge) found on this system."
    )


def _cdp_http_url(cdp_port: int) -> str:
    return f"http://127.0.0.1:{cdp_port}"


def is_cdp_running(cdp_port: int | None = None) -> bool:
    """Return True if a browser CDP endpoint is reachable on cdp_port."""
    port = cdp_port if cdp_port is not None else load_config().cdp_port
    try:
        resp = httpx.get(f"{_cdp_http_url(port)}/json/version", timeout=0.6)
        return resp.status_code == 200
    except httpx.HTTPError:
        return False


def launch_browser(cdp_port: int | None = None) -> None:
    """Launch the browser detached with dedicated profile, CDP port, and no promo tabs."""
    cfg = load_config()
    port = cdp_port if cdp_port is not None else cfg.cdp_port
    exe = find_browser_executable(cfg.browser)
    profile_dir = get_browser_profile_dir()

    # Prevent first-run welcome/promo tabs in a fresh dedicated profile.
    (profile_dir / "First Run").touch(exist_ok=True)

    cmd = [
        exe,
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={port}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-sync",
        "--disable-session-crashed-bubble",
        "--hide-crash-restore-bubble",
        "--disable-features=ChromeWhatsNewUI",
        "about:blank",
    ]
    logger.info("Launching browser for CDP on port %d: %s", port, exe)

    popen_kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform.startswith("win"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    subprocess.Popen(cmd, **popen_kwargs)


def ensure_browser_running(cdp_port: int | None = None, timeout: float = 12.0) -> int:
    """Ensure the dedicated CDP browser is running and return the CDP port."""
    port = cdp_port if cdp_port is not None else load_config().cdp_port
    if is_cdp_running(port):
        return port

    launch_browser(port)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_cdp_running(port):
            return port
        time.sleep(0.25)

    raise TimeoutError(
        f"Timed out waiting for browser CDP endpoint on port {port}."
    )


def _grant_microphone_permission(browser, page) -> None:
    """Grant audioCapture permission for ChatGPT via CDP."""
    payload = {
        "origin": DEFAULT_ANCHOR_URL,
        "permissions": ["audioCapture"],
    }
    try:
        cdp = browser.new_browser_cdp_session()
        cdp.send("Browser.grantPermissions", payload)
        cdp.detach()
        return
    except Exception:
        pass

    try:
        cdp = page.context.new_cdp_session(page)
        cdp.send("Browser.grantPermissions", payload)
        cdp.detach()
    except Exception as exc:
        logger.warning("Could not grant audioCapture permission via CDP: %s", exc)


def _is_chatgpt_url(url: str) -> bool:
    if not url:
        return False
    netloc = urlparse(url).netloc.lower()
    return netloc == "chatgpt.com" or netloc.endswith(".chatgpt.com")


def _is_conversation_url(url: str) -> bool:
    if not _is_chatgpt_url(url):
        return False
    return "/c/" in urlparse(url).path


def _is_blank_tab(url: str) -> bool:
    return url in ("", "about:blank", "chrome://newtab/", "edge://newtab/")


def _all_pages(browser) -> list:
    pages = []
    for ctx in browser.contexts:
        pages.extend(ctx.pages)
    return pages


def _pick_or_create_page(browser):
    pages = _all_pages(browser)
    for page in pages:
        if _is_blank_tab(page.url):
            return page
    if browser.contexts:
        return browser.contexts[0].new_page()
    return browser.new_context().new_page()


def _pick_active_chatgpt_page(pages: list):
    """Return the active/visible ChatGPT tab if open, else the most recent ChatGPT tab."""
    chatgpt_pages = [pg for pg in pages if _is_chatgpt_url(pg.url)]
    if not chatgpt_pages:
        return None
    for pg in chatgpt_pages:
        try:
            if pg.evaluate("document.visibilityState === 'visible'"):
                return pg
        except Exception:
            continue
    return chatgpt_pages[-1]


def _close_junk_tabs(browser, keep_page) -> None:
    """Close blank, internal, or promo tabs that are not ChatGPT."""
    for pg in _all_pages(browser):
        if pg is keep_page:
            continue
        if not _is_chatgpt_url(pg.url):
            try:
                pg.close()
            except Exception:
                pass


def _has_chatgpt_session_cookie(cookies: list[dict]) -> bool:
    """Return True if cookies contain a non-empty NextAuth session token (including chunked .0/.1)."""
    for c in cookies:
        name = str(c.get("name", ""))
        value = str(c.get("value", ""))
        if value and "next-auth.session-token" in name:
            return True
    return False


def _sync_chatgpt_linked_from_context(context) -> bool:
    """Check ChatGPT session cookies and persist chatgpt_linked in state.json."""
    try:
        cookies = context.cookies([DEFAULT_ANCHOR_URL])
    except Exception:
        return is_chatgpt_linked()

    linked = _has_chatgpt_session_cookie(cookies)
    set_chatgpt_linked(linked)
    return linked


def _fetch_chatgpt_cookies_via_cdp_ws(port: int) -> list[dict] | None:
    """Query cookies directly via CDP WebSocket (Storage.getCookies) without spawning Playwright."""
    try:
        from websockets.sync.client import connect
    except ImportError:
        return None

    try:
        resp = httpx.get(f"{_cdp_http_url(port)}/json/version", timeout=0.6)
        if resp.status_code != 200:
            return None
        ws_url = resp.json().get("webSocketDebuggerUrl")
        if not ws_url:
            return None

        with connect(ws_url, open_timeout=1.0, close_timeout=1.0) as ws:
            ws.send(json.dumps({"id": 1, "method": "Storage.getCookies"}))
            for _ in range(10):
                raw = ws.recv(timeout=1.0)
                msg = json.loads(raw)
                if msg.get("id") == 1:
                    cookies = msg.get("result", {}).get("cookies", [])
                    return [
                        c
                        for c in cookies
                        if str(c.get("domain", "")).lstrip(".").lower().endswith("chatgpt.com")
                    ]
    except Exception as exc:
        logger.debug("CDP WebSocket cookie check failed: %s", exc)
    return None


def refresh_chatgpt_linked_status(cdp_port: int | None = None, force: bool = False) -> bool:
    """Return current ChatGPT link status using lightweight CDP WebSocket cookie check."""
    global _LAST_COOKIE_CHECK_AT

    port = cdp_port if cdp_port is not None else load_config().cdp_port
    if not is_cdp_running(port):
        return is_chatgpt_linked()

    now = time.monotonic()
    if not force and (now - _LAST_COOKIE_CHECK_AT) < _COOKIE_CHECK_INTERVAL_SECONDS:
        return is_chatgpt_linked()

    cookies = _fetch_chatgpt_cookies_via_cdp_ws(port)
    if cookies is None:
        return is_chatgpt_linked()

    linked = _has_chatgpt_session_cookie(cookies)
    set_chatgpt_linked(linked)
    _LAST_COOKIE_CHECK_AT = time.monotonic()
    return linked


def _schedule_session_url_sync(port: int, delay_seconds: float = 1.8) -> None:
    """Capture the initial default_session_url in the background if not pinned yet."""

    def _worker() -> None:
        time.sleep(delay_seconds)
        if get_default_session_url() is not None:
            return
        try:
            resp = httpx.get(f"{_cdp_http_url(port)}/json/list", timeout=0.8)
            if resp.status_code != 200:
                return
            targets = resp.json()
            for target in targets:
                if target.get("type") != "page":
                    continue
                url = str(target.get("url", ""))
                if _is_conversation_url(url):
                    set_default_session_url(url)
                    logger.info("Pinned initial default_session_url in background: %s", url)
                    return
        except Exception as exc:
            logger.debug("Background session URL sync skipped: %s", exc)

    threading.Thread(target=_worker, name="gptwake-session-sync", daemon=True).start()


def is_voice_mode_active_cdp(cdp_port: int | None = None) -> bool:
    """Fast check (~15ms) via CDP WebSocket whether Voice Mode is currently active on any ChatGPT tab."""
    port = cdp_port if cdp_port is not None else load_config().cdp_port
    try:
        from websockets.sync.client import connect
    except ImportError:
        return False

    try:
        resp = httpx.get(f"{_cdp_http_url(port)}/json/list", timeout=0.5)
        if resp.status_code != 200:
            return False
        targets = resp.json()
    except Exception:
        return False

    selector_js = json.dumps(VOICE_ACTIVE_COMBINED)
    expr = (
        f"Array.from(document.querySelectorAll({selector_js}))"
        ".some(el => el.offsetParent !== null || el.getClientRects().length > 0)"
    )

    for target in targets:
        if target.get("type") != "page":
            continue
        url = str(target.get("url", ""))
        ws_url = target.get("webSocketDebuggerUrl")
        if not ws_url or not _is_chatgpt_url(url):
            continue
        try:
            with connect(ws_url, open_timeout=0.8, close_timeout=0.8) as ws:
                ws.send(
                    json.dumps(
                        {
                            "id": 1,
                            "method": "Runtime.evaluate",
                            "params": {"expression": expr, "returnByValue": True},
                        }
                    )
                )
                for _ in range(10):
                    msg = json.loads(ws.recv(timeout=0.8))
                    if msg.get("id") == 1:
                        val = msg.get("result", {}).get("result", {}).get("value")
                        if val is True:
                            return True
                        break
        except Exception as exc:
            logger.debug("CDP WebSocket voice-active check failed for %s: %s", url, exc)
    return False


def _page_has_conversation_error(page) -> bool:
    try:
        body_text = page.locator("body").inner_text(timeout=2000).lower()
    except Exception:
        return False
    error_markers = (
        "unable to load conversation",
        "conversation not found",
        "this conversation doesn't exist",
    )
    return any(marker in body_text for marker in error_markers)


def _is_voice_mode_active(page) -> bool:
    try:
        for el in page.locator(VOICE_ACTIVE_COMBINED).all():
            if el.is_visible():
                return True
    except Exception:
        pass
    return False


def _click_voice_mode_button(page, timeout_seconds: float = 10.0) -> bool:
    """Wait for the Voice Mode button and perform a trusted click on the first visible match."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _is_voice_mode_active(page):
            logger.info("Voice Mode became active; skipping click.")
            return True

        try:
            for el in page.locator(VOICE_START_COMBINED).all():
                if el.is_visible() and el.is_enabled():
                    el.click(timeout=3000)
                    logger.info("Clicked Voice Mode button.")
                    return True
        except Exception:
            pass

        time.sleep(0.15)

    logger.warning(
        "Voice Mode button not found within %.1fs. Tried selectors: %s",
        timeout_seconds,
        ", ".join(VOICE_START_SELECTORS),
    )
    return False


def _open_login_window_unlocked(cdp_port: int | None = None) -> str:
    from playwright.sync_api import sync_playwright

    port = ensure_browser_running(cdp_port)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(_cdp_http_url(port))
        try:
            pages = _all_pages(browser)
            page = next((pg for pg in pages if _is_chatgpt_url(pg.url)), None)
            if page is None:
                page = _pick_or_create_page(browser)
                page.goto(DEFAULT_ANCHOR_URL, wait_until="domcontentloaded")
            _grant_microphone_permission(browser, page)
            _close_junk_tabs(browser, page)
            _sync_chatgpt_linked_from_context(page.context)
            page.bring_to_front()
            return page.url
        finally:
            browser.close()


def open_login_window(cdp_port: int | None = None) -> str:
    """Open or focus a ChatGPT tab in the dedicated profile for one-time manual login."""
    with _BROWSER_LOCK:
        return _open_login_window_unlocked(cdp_port)


def relink_chatgpt_account(cdp_port: int | None = None) -> str:
    """Clear ChatGPT/OpenAI session data and open a fresh login window."""
    global _LAST_COOKIE_CHECK_AT
    from playwright.sync_api import sync_playwright

    port = cdp_port if cdp_port is not None else load_config().cdp_port
    with _BROWSER_LOCK:
        if is_cdp_running(port):
            with sync_playwright() as p:
                browser = p.chromium.connect_over_cdp(_cdp_http_url(port))
                try:
                    for ctx in browser.contexts:
                        for domain in ("chatgpt.com", "openai.com"):
                            try:
                                ctx.clear_cookies(domain=domain)
                            except Exception:
                                pass
                    for pg in _all_pages(browser):
                        if _is_chatgpt_url(pg.url):
                            try:
                                pg.goto(DEFAULT_ANCHOR_URL, wait_until="domcontentloaded")
                            except Exception:
                                pass
                finally:
                    browser.close()
        else:
            profile_dir = get_browser_profile_dir()
            shutil.rmtree(profile_dir, ignore_errors=True)
            profile_dir.mkdir(parents=True, exist_ok=True)

        set_chatgpt_linked(False)
        set_default_session_url(None)
        _LAST_COOKIE_CHECK_AT = 0.0
        return _open_login_window_unlocked(port)


def activate_voice_session(
    anchor: str | None = None, cdp_port: int | None = None
) -> str:
    """Ensure ChatGPT is open in the dedicated CDP browser and activate Voice Mode."""
    from playwright.sync_api import sync_playwright

    cfg = load_config()
    effective_anchor = cfg.anchor if anchor is None else anchor
    is_default_anchor = effective_anchor.strip().lower() == "default"
    port = cdp_port if cdp_port is not None else cfg.cdp_port

    with _BROWSER_LOCK:
        ensure_browser_running(port)
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(_cdp_http_url(port))
            try:
                pages = _all_pages(browser)
                page = None

                if not is_default_anchor:
                    target_url = resolve_anchor_url(effective_anchor)
                    logger.info(
                        "Target URL selected for trigger (anchor=%s): %s",
                        effective_anchor,
                        target_url,
                    )
                    normalized_target = target_url.rstrip("/")
                    for pg in pages:
                        if pg.url.rstrip("/") == normalized_target:
                            page = pg
                            break
                    if page is None:
                        page = _pick_or_create_page(browser)
                        page.goto(target_url, wait_until="domcontentloaded")
                else:
                    # If any ChatGPT tab is already open, stay on the active ChatGPT tab.
                    # Only fall back to the pinned default_session_url when no ChatGPT tab is open.
                    page = _pick_active_chatgpt_page(pages)
                    if page is not None:
                        logger.info(
                            "Target URL selected for trigger (anchor=default, open tab): %s",
                            page.url,
                        )
                    else:
                        default_url = get_default_session_url()
                        page = _pick_or_create_page(browser)
                        if default_url:
                            logger.info(
                                "Target URL selected for trigger (anchor=default, pinned default_session_url): %s",
                                default_url,
                            )
                            try:
                                page.goto(default_url, wait_until="domcontentloaded")
                                page.wait_for_timeout(1000)
                                if _page_has_conversation_error(page):
                                    logger.info(
                                        "Pinned default session %s unavailable; clearing and falling back to %s",
                                        default_url,
                                        DEFAULT_ANCHOR_URL,
                                    )
                                    set_default_session_url(None)
                                    page.goto(
                                        DEFAULT_ANCHOR_URL, wait_until="domcontentloaded"
                                    )
                            except Exception as exc:
                                logger.warning(
                                    "Failed to open default_session_url %s (%s); falling back to %s",
                                    default_url,
                                    exc,
                                    DEFAULT_ANCHOR_URL,
                                )
                                page.goto(
                                    DEFAULT_ANCHOR_URL, wait_until="domcontentloaded"
                                )
                        else:
                            logger.info(
                                "Target URL selected for trigger (anchor=default, new): %s",
                                DEFAULT_ANCHOR_URL,
                            )
                            page.goto(
                                DEFAULT_ANCHOR_URL, wait_until="domcontentloaded"
                            )

                _grant_microphone_permission(browser, page)
                _close_junk_tabs(browser, page)
                page.bring_to_front()

                clicked = False
                if _is_voice_mode_active(page):
                    logger.info("Voice Mode already active on %s; no click needed.", page.url)
                else:
                    clicked = _click_voice_mode_button(page, timeout_seconds=10.0)

                _sync_chatgpt_linked_from_context(page.context)

                current_url = page.url
                if is_default_anchor and get_default_session_url() is None:
                    if _is_conversation_url(current_url):
                        set_default_session_url(current_url)
                        logger.info("Pinned initial default_session_url: %s", current_url)
                    elif clicked:
                        _schedule_session_url_sync(port, delay_seconds=1.8)

                return current_url
            finally:
                browser.close()
