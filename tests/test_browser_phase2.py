"""Unit tests for Phase 2 Step 1 (browser CDP manager, state.json, trigger)."""

from __future__ import annotations

import inspect
import threading
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from gptwake import browser, cli, config, daemon, trigger


def test_state_json_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    assert config.get_last_session_url() is None

    config.set_last_session_url("https://chatgpt.com/c/abc-123")
    assert config.get_last_session_url() == "https://chatgpt.com/c/abc-123"
    assert (tmp_path / "state.json").is_file()

    config.set_last_session_url(None)
    assert config.get_last_session_url() is None


def test_config_has_cdp_port_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))
    cfg = config.load_config()
    assert cfg.cdp_port == config.DEFAULT_CDP_PORT == 9222
    assert cfg.browser == "auto"


def test_default_anchor_uses_pinned_conversation_despite_other_selected_tab(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))
    config.set_last_session_url("https://chatgpt.com/c/saved-999")

    # Simulate an unfocused old chat tab, a focused New Chat tab, and a junk promo tab
    old_tab = MagicMock()
    old_tab.url = "https://chatgpt.com/c/saved-999/?model=auto#bottom"
    old_tab.evaluate.return_value = False

    new_chat_tab = MagicMock()
    new_chat_tab.url = "https://chatgpt.com/"
    new_chat_tab.evaluate.return_value = True

    junk_tab = MagicMock()
    junk_tab.url = "edge://welcome/"

    hidden_btn = MagicMock()
    hidden_btn.is_visible.return_value = False
    visible_btn = MagicMock()
    visible_btn.is_visible.return_value = True
    visible_btn.is_enabled.return_value = True

    def locator_side_effect(selector):
        loc = MagicMock()
        if selector == "body":
            loc.inner_text.return_value = "ChatGPT"
        elif selector == browser.VOICE_START_COMBINED:
            loc.all.return_value = [hidden_btn, visible_btn]
        else:
            loc.all.return_value = []
        return loc

    old_tab.locator.side_effect = locator_side_effect

    ctx = MagicMock()
    ctx.pages = [old_tab, new_chat_tab, junk_tab]
    ctx.cookies.return_value = [{"name": "__Secure-next-auth.session-token.0", "value": "tok"}]
    old_tab.context = ctx
    ctx.new_cdp_session.return_value.send.return_value = {
        "targetInfo": {"targetId": "existing-target"}
    }

    cdp = MagicMock()
    pw_browser = MagicMock()
    pw_browser.contexts = [ctx]
    pw_browser.new_browser_cdp_session.return_value = cdp

    pw_ctx = MagicMock()
    pw_ctx.chromium.connect_over_cdp.return_value = pw_browser

    pw_cm = MagicMock()
    pw_cm.__enter__.return_value = pw_ctx
    pw_cm.__exit__.return_value = False

    with (
        patch("gptwake.browser.ensure_browser_running", return_value=9222),
        patch("gptwake.browser._schedule_session_url_sync") as m_sync,
        patch(
            "gptwake.browser._open_background_page", return_value=(new_chat_tab, "target-1")
        ) as open_page,
        patch("playwright.sync_api.sync_playwright", return_value=pw_cm),
    ):
        result = trigger.trigger_wake("default", track_tab=True)

    assert result == (old_tab.url, "existing-target")
    open_page.assert_not_called()
    old_tab.goto.assert_not_called()
    old_tab.bring_to_front.assert_not_called()
    new_chat_tab.goto.assert_not_called()
    visible_btn.click.assert_called_once_with(timeout=3000)
    junk_tab.close.assert_not_called()
    # Already-pinned default_session_url must NOT be cleared or overwritten
    m_sync.assert_not_called()
    assert config.get_default_session_url() == "https://chatgpt.com/c/saved-999"
    assert config.is_chatgpt_linked() is True


def test_refresh_chatgpt_linked_status_uses_cdp_ws_without_playwright(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))
    browser._LAST_COOKIE_CHECK_AT = 0.0

    with (
        patch("gptwake.browser.is_cdp_running", return_value=True),
        patch(
            "gptwake.browser._fetch_chatgpt_cookies_via_cdp_ws",
            return_value=[{"name": "__Secure-next-auth.session-token.0", "value": "abc"}],
        ),
    ):
        assert browser.refresh_chatgpt_linked_status(9222, force=True) is True
        assert config.is_chatgpt_linked() is True


@pytest.mark.parametrize(("value", "expected"), [(True, "active"), (False, "inactive")])
def test_voice_session_status_checks_only_the_tracked_tab(value, expected):
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = [
        {
            "id": "other",
            "type": "page",
            "url": "https://chatgpt.com/c/other",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/2",
        },
        {
            "id": "tracked",
            "type": "page",
            "url": "https://chatgpt.com/c/active-1",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1",
        },
    ]

    fake_ws = MagicMock()
    fake_ws.recv.return_value = (
        '{"id": 1, "result": {"result": {"type": "boolean", "value": ' + str(value).lower() + "}}}"
    )
    fake_ws_cm = MagicMock()
    fake_ws_cm.__enter__.return_value = fake_ws
    fake_ws_cm.__exit__.return_value = False

    with (
        patch("gptwake.browser.httpx.get", return_value=fake_resp),
        patch("websockets.sync.client.connect", return_value=fake_ws_cm) as connect,
    ):
        assert browser.voice_session_status(9222, "tracked") == expected
        assert browser.voice_session_status(9222, "missing") == "closed"

    connect.assert_called_once_with(
        "ws://127.0.0.1:9222/devtools/page/1", open_timeout=0.8, close_timeout=0.2
    )


def test_find_browser_respects_os_default_and_config(monkeypatch):
    with (
        patch("gptwake.browser._detect_os_default_browser", return_value="edge"),
        patch(
            "gptwake.browser._find_windows_browser", return_value="C:\\Edge\\msedge.exe"
        ) as m_win,
        patch(
            "gptwake.browser._find_linux_browser", return_value="/usr/bin/microsoft-edge"
        ) as m_lin,
    ):
        exe = browser.find_browser_executable("auto")
        if m_win.called:
            assert m_win.call_args[0][0][0] == "edge"
            assert exe == "C:\\Edge\\msedge.exe"
        else:
            assert m_lin.call_args[0][0][0] == "edge"
            assert exe == "/usr/bin/microsoft-edge"


def test_launch_browser_creates_first_run_and_passes_anti_promo_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "cfg"))

    with (
        patch("gptwake.browser.find_browser_executable", return_value="chrome.exe"),
        patch("gptwake.browser.subprocess.Popen") as m_popen,
    ):
        browser.launch_browser(9222)

    assert (tmp_path / "browser_profile" / "First Run").is_file()
    cmd = m_popen.call_args[0][0]
    assert "--no-first-run" in cmd
    assert "--disable-features=ChromeWhatsNewUI" in cmd
    assert "about:blank" in cmd


def test_background_launch_starts_without_a_blank_tab(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "cfg"))

    with (
        patch("gptwake.browser.find_browser_executable", return_value="chrome.exe"),
        patch("gptwake.browser.subprocess.Popen") as popen,
    ):
        browser.launch_browser(9222, background=True)

    command = popen.call_args.args[0]
    assert "--no-startup-window" in command
    assert "about:blank" not in command


def test_activate_voice_session_skips_click_when_already_active(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))

    page = MagicMock()
    page.url = "https://chatgpt.com/c/session-1"

    active_btn = MagicMock()
    active_btn.is_visible.return_value = True
    active_loc = MagicMock()
    active_loc.all.return_value = [active_btn]
    page.locator.return_value = active_loc

    ctx = MagicMock()
    ctx.pages = [page]

    cdp = MagicMock()
    pw_browser = MagicMock()
    pw_browser.contexts = [ctx]
    pw_browser.new_browser_cdp_session.return_value = cdp

    pw_ctx = MagicMock()
    pw_ctx.chromium.connect_over_cdp.return_value = pw_browser

    pw_cm = MagicMock()
    pw_cm.__enter__.return_value = pw_ctx
    pw_cm.__exit__.return_value = False

    with (
        patch("gptwake.browser.ensure_browser_running", return_value=9222),
        patch("gptwake.browser._open_background_page", return_value=(page, "target-1")),
        patch("playwright.sync_api.sync_playwright", return_value=pw_cm),
    ):
        url = trigger.trigger_wake("default")

    assert url == "https://chatgpt.com/c/session-1"
    page.bring_to_front.assert_not_called()
    page.goto.assert_called_once_with("https://chatgpt.com", wait_until="domcontentloaded")
    cdp.send.assert_called_once_with(
        "Browser.grantPermissions",
        {"origin": "https://chatgpt.com", "permissions": ["audioCapture"]},
    )
    assert config.get_last_session_url() == "https://chatgpt.com/c/session-1"


def test_activate_voice_session_clicks_start_button_and_saves_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))
    config.set_last_session_url("https://chatgpt.com/c/old-session")

    page = MagicMock()
    page.url = "https://chatgpt.com/c/old-session"

    hidden_btn = MagicMock()
    hidden_btn.is_visible.return_value = False
    visible_btn = MagicMock()
    visible_btn.is_visible.return_value = True
    visible_btn.is_enabled.return_value = True

    def locator_side_effect(selector):
        loc = MagicMock()
        if selector == browser.VOICE_START_COMBINED:
            loc.all.return_value = [hidden_btn, visible_btn]
        else:
            loc.all.return_value = []
        return loc

    page.locator.side_effect = locator_side_effect

    ctx = MagicMock()
    ctx.pages = []
    ctx.new_page.return_value = page

    cdp = MagicMock()
    pw_browser = MagicMock()
    pw_browser.contexts = [ctx]
    pw_browser.new_browser_cdp_session.return_value = cdp

    pw_ctx = MagicMock()
    pw_ctx.chromium.connect_over_cdp.return_value = pw_browser

    pw_cm = MagicMock()
    pw_cm.__enter__.return_value = pw_ctx
    pw_cm.__exit__.return_value = False

    with (
        patch("gptwake.browser.ensure_browser_running", return_value=9222),
        patch("gptwake.browser._open_background_page", return_value=(page, "target-1")),
        patch("playwright.sync_api.sync_playwright", return_value=pw_cm),
    ):
        url = browser.activate_voice_session(anchor="default")

    assert url == "https://chatgpt.com/c/old-session"
    page.goto.assert_called_once_with(
        "https://chatgpt.com/c/old-session", wait_until="domcontentloaded"
    )
    page.bring_to_front.assert_not_called()
    hidden_btn.click.assert_not_called()
    visible_btn.click.assert_called_once_with(timeout=3000)


@pytest.mark.parametrize("voice_status", ["active", "inactive", None])
def test_activate_voice_session_keeps_loaded_tab_available_for_retry(
    voice_status, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path))
    page = MagicMock(url="https://chatgpt.com/")
    page.is_closed.return_value = False
    page.locator.return_value.all.return_value = []
    page.wait_for_function.side_effect = PlaywrightTimeoutError("Voice confirmation timed out")
    context = MagicMock(pages=[])
    remote = MagicMock(contexts=[context])
    playwright = MagicMock()
    playwright.__enter__.return_value.chromium.connect_over_cdp.return_value = remote

    def open_page(_browser):
        context.pages.append(page)
        return page, "target-1"

    with (
        patch("gptwake.browser.ensure_browser_running", return_value=9222),
        patch("gptwake.browser._open_background_page", side_effect=open_page) as open_background,
        patch("gptwake.browser._page_target_id", return_value="target-1"),
        patch("gptwake.browser._click_voice_mode_button", return_value=voice_status is not None),
        patch("gptwake.browser.voice_session_status", return_value=voice_status) as status,
        patch("gptwake.browser._schedule_session_url_sync"),
        patch("playwright.sync_api.sync_playwright", return_value=playwright),
    ):
        for _ in range(2):
            if voice_status == "active":
                assert browser.activate_voice_session(anchor="default", track_tab=True) == (
                    page.url,
                    "target-1",
                )
            else:
                error = "Could not start" if voice_status is None else "Could not confirm"
                with pytest.raises(RuntimeError, match=error):
                    browser.activate_voice_session(anchor="default", track_tab=True)

    assert status.call_count == (0 if voice_status is None else 2)
    open_background.assert_called_once()
    page.close.assert_not_called()
    page.bring_to_front.assert_not_called()


@pytest.mark.parametrize("running", [False, True])
def test_cli_web_never_enables_detection(running, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda: config.GPTWakeConfig(port=8765))
    platform = MagicMock()
    status = {"pid": 1, "engine_enabled": False}
    with (
        patch("gptwake.cli._fetch_status", side_effect=[status] if running else [None, status]),
        patch("gptwake.cli.get_platform", return_value=platform),
        patch("gptwake.cli._read_pid", return_value=None),
        patch("gptwake.cli.get_log_file", return_value=tmp_path / "gptwake.log"),
        patch("gptwake.cli._update_settings") as update,
        patch("gptwake.cli.webbrowser.open") as open_web,
    ):
        cli.web()
    if running:
        platform.spawn_daemon.assert_not_called()
    else:
        assert platform.spawn_daemon.call_args.args[0][-1] == "--no-engine"
    update.assert_not_called()
    open_web.assert_called_once_with("http://127.0.0.1:8765/", new=2)


def test_cli_start_enables_detection_on_existing_dashboard_daemon():
    with (
        patch("gptwake.cli.load_config", return_value=config.GPTWakeConfig(port=8765)),
        patch("gptwake.cli._fetch_status", return_value={"pid": 1, "engine_enabled": False}),
        patch("gptwake.cli._update_settings", return_value={"enabled": True}) as update,
    ):
        cli.start()
    update.assert_called_once_with(8765, "engine", {"enabled": True})


def test_daemon_web_and_api_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path / "data"))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "cfg"))

    state = daemon.DaemonState(port=8765, stop_event=threading.Event())
    app = daemon.create_app(state)

    # Verify browser-calling routes are sync functions (run on threadpool, not event loop)
    for route in app.routes:
        if getattr(route, "path", None) in {
            "/trigger",
            "/api/trigger",
            "/api/browser/login",
            "/api/browser/relink",
        }:
            assert not inspect.iscoroutinefunction(route.endpoint)

    client = TestClient(app)

    # GET / returns Web UI HTML
    resp = client.get("/")
    assert resp.status_code == 200
    assert "GPTWake Control Panel" in resp.text

    # GET /api/status
    with (
        patch("gptwake.daemon.is_cdp_running", return_value=False),
        patch("gptwake.daemon.refresh_chatgpt_linked_status", return_value=True),
        patch("gptwake.daemon._safe_autostart_enabled", return_value=False),
    ):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "running"
        assert body["anchor"] == "default"
        assert body["chatgpt_linked"] is True
        assert body["browser_connected"] is False
        assert body["auto_end_voice"] is True

    assert client.post("/api/voice/auto-end", json={"enabled": False}).json() == {"enabled": False}
    assert config.load_config().auto_end_voice is False

    # POST /api/anchor (invalid + valid)
    assert client.post("/api/anchor", json={"url": "not-a-url"}).status_code == 400
    resp = client.post("/api/anchor", json={"url": "https://chatgpt.com/c/test-123"})
    assert resp.status_code == 200
    assert resp.json()["anchor"] == "https://chatgpt.com/c/test-123"

    # POST /api/anchor/reset clears anchor and last_session_url
    config.set_last_session_url("https://chatgpt.com/c/test-123")
    resp = client.post("/api/anchor/reset")
    assert resp.status_code == 200
    assert resp.json()["anchor"] == "default"
    assert config.get_last_session_url() is None

    # POST /api/browser/login, POST /api/browser/relink & POST /api/trigger
    with patch("gptwake.daemon.open_login_window", return_value="https://chatgpt.com") as m_login:
        resp = client.post("/api/browser/login")
        assert resp.status_code == 200
        assert resp.json() == {"opened": True, "url": "https://chatgpt.com"}
        m_login.assert_called_once()

    with patch(
        "gptwake.daemon.relink_chatgpt_account", return_value="https://chatgpt.com"
    ) as m_relink:
        resp = client.post("/api/browser/relink")
        assert resp.status_code == 200
        assert resp.json() == {"relinked": True, "url": "https://chatgpt.com"}
        m_relink.assert_called_once()

    with patch(
        "gptwake.daemon.trigger_wake", return_value=("https://chatgpt.com/c/xyz", "target-1")
    ) as m_trig:
        resp = client.post("/api/trigger")
        assert resp.status_code == 200
        assert resp.json() == {"triggered": True, "url": "https://chatgpt.com/c/xyz"}
        m_trig.assert_called_once()

    # POST /api/autostart
    fake_platform = MagicMock()
    fake_platform.is_autostart_enabled.side_effect = [True, False]
    with patch("gptwake.daemon.get_platform", return_value=fake_platform):
        assert client.post("/api/autostart", json={"enabled": True}).json() == {"enabled": True}
        fake_platform.enable_autostart.assert_called_once()
        assert client.post("/api/autostart", json={"enabled": False}).json() == {"enabled": False}
        fake_platform.disable_autostart.assert_called_once()

    # POST /api/engine toggles listening without stopping the daemon.
    response = client.post("/api/engine", json={"enabled": False})
    assert response.json() == {"enabled": False, "engine_state": "disabled"}
    assert state.capture_stop.is_set()
    response = client.post("/api/engine", json={"enabled": True})
    assert response.json() == {"enabled": True, "engine_state": "paused"}

    # POST /api/threshold (invalid + valid live update)
    fake_engine = MagicMock()
    fake_engine.threshold = config.DEFAULT_THRESHOLD
    state.engine = fake_engine
    state.active_model = config.DEFAULT_MODEL

    assert client.post("/api/threshold", json={"threshold": 0.05}).status_code == 400
    assert client.post("/api/threshold", json={"threshold": 1.2}).status_code == 400
    resp = client.post("/api/threshold", json={"threshold": 0.88})
    assert resp.status_code == 200
    assert resp.json() == {"threshold": 0.88, "applied_live": True}
    assert fake_engine.threshold == 0.88
    assert config.load_config().threshold == 0.88

    # POST /api/stop
    resp = client.post("/api/stop")
    assert resp.status_code == 200
    assert resp.json() == {"stopping": True}
    assert state.stop_event.is_set()


def test_new_default_session_watches_only_its_own_tab(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path / "data"))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "config"))
    pending = config.begin_default_session()
    response = MagicMock()
    response.json.return_value = [
        {"id": "other-tab", "url": "https://chatgpt.com/c/wrong"},
        {"id": "new-tab", "url": "https://chatgpt.com/c/correct"},
    ]

    class ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    with (
        patch("gptwake.browser.threading.Thread", ImmediateThread),
        patch("gptwake.browser.httpx.get", return_value=response),
    ):
        browser._schedule_session_url_sync(9222, "new-tab", pending)

    assert config.get_default_session_url() == "https://chatgpt.com/c/correct"


def test_reset_default_invalidates_pending_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path / "data"))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "config"))
    pending = config.begin_default_session()
    config.set_default_session_url(None)

    assert not config.pin_default_session("https://chatgpt.com/c/old", pending)
    assert config.get_default_session_url() is None


def test_session_url_sync_waits_for_conversation_url(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path / "data"))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "config"))
    pending = config.begin_default_session()
    first, second = MagicMock(), MagicMock()
    first.json.return_value = [{"id": "new", "url": "https://chatgpt.com/"}]
    second.json.return_value = [{"id": "new", "url": "https://chatgpt.com/c/new"}]

    class ImmediateThread:
        def __init__(self, *, target, **_kwargs):
            self.target = target

        def start(self):
            self.target()

    with (
        patch("gptwake.browser.threading.Thread", ImmediateThread),
        patch("gptwake.browser.httpx.get", side_effect=[first, second]),
        patch("gptwake.browser.time.sleep"),
    ):
        browser._schedule_session_url_sync(9222, "new", pending)

    assert config.get_default_session_url() == "https://chatgpt.com/c/new"


def test_pinned_default_is_preserved_when_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "user_data_dir", lambda _app: str(tmp_path / "data"))
    monkeypatch.setattr(config, "user_config_dir", lambda _app: str(tmp_path / "config"))
    config.set_default_session_url("https://chatgpt.com/c/saved")
    page = MagicMock()
    page.locator.return_value.inner_text.return_value = "conversation not found"
    remote = MagicMock()
    play = MagicMock()
    play.chromium.connect_over_cdp.return_value = remote
    manager = MagicMock()
    manager.__enter__.return_value = play

    with (
        patch("gptwake.browser.ensure_browser_running", return_value=9222),
        patch("gptwake.browser._open_background_page", return_value=(page, "target-1")),
        patch("playwright.sync_api.sync_playwright", return_value=manager),
    ):
        with pytest.raises(RuntimeError, match="Saved default conversation is unavailable"):
            browser.activate_voice_session(anchor="default")

    assert config.get_default_session_url() == "https://chatgpt.com/c/saved"
