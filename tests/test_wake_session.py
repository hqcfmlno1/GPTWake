from threading import Event
from unittest.mock import patch

import numpy as np
import pytest

from gptwake.engine import WINDOW_SAMPLES, WakeWordEngine


def test_wake_stops_capture_before_the_next_read():
    stop = Event()
    reads = []

    class Stream:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, count):
            reads.append(count)
            return np.zeros((count, 1), dtype=np.float32), False

    engine = WakeWordEngine.__new__(WakeWordEngine)
    engine.input_device = None
    engine.threshold = 0.5
    engine.cooldown_seconds = 0
    engine.score_window = lambda audio: 0.9
    with (
        patch("gptwake.engine.microphone_rate", return_value=16000),
        patch("gptwake.engine.sd.InputStream", Stream),
    ):
        detected = engine.run_loop(stop, lambda score: True)
    assert detected is True
    assert sum(reads) == WINDOW_SAMPLES
    assert all(count <= 3200 for count in reads)


def test_interrupt_during_read_never_scores_a_stale_window():
    stop = Event()
    scored = []

    class Stream:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, count):
            stop.set()
            return np.ones((count, 1), dtype=np.float32), False

    engine = WakeWordEngine.__new__(WakeWordEngine)
    engine.input_device = None
    engine.threshold = 0.5
    engine.cooldown_seconds = 0
    engine.score_window = lambda audio: scored.append(audio) or 0.0
    with (
        patch("gptwake.engine.microphone_rate", return_value=16000),
        patch("gptwake.engine.sd.InputStream", Stream),
    ):
        engine.run_loop(stop, lambda score: True)
    assert not scored


def test_fresh_stream_starts_with_new_audio_after_session():
    stop = Event()
    seen = []
    streams = iter([1, 2])

    class Stream:
        def __init__(self, **kwargs):
            self.value = next(streams)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, count):
            return np.full((count, 1), self.value, dtype=np.float32), False

    engine = WakeWordEngine.__new__(WakeWordEngine)
    engine.input_device = None
    engine.threshold = 0.5
    engine.cooldown_seconds = 0
    engine.score_window = lambda audio: seen.append(audio.copy()) or 0.9
    with (
        patch("gptwake.engine.microphone_rate", return_value=16000),
        patch("gptwake.engine.sd.InputStream", Stream),
    ):
        assert engine.run_loop(stop, lambda score: True)
        assert engine.run_loop(stop, lambda score: True)
    assert np.all(seen[0] == 1)
    assert np.all(seen[1] == 2)


def test_session_pauses_capture_and_releases_it_on_failure():
    from gptwake import daemon

    state = daemon.DaemonState(port=8765, stop_event=Event())
    with patch("gptwake.daemon.trigger_wake", side_effect=RuntimeError("failed")):
        try:
            daemon._start_session(state)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Expected the activation failure")
    assert not state.capture_stop.is_set()
    assert state.session_target is None


def test_session_stops_capture_before_activation():
    from gptwake import daemon

    state = daemon.DaemonState(port=8765, stop_event=Event())

    def activate(*, track_tab):
        assert state.capture_stop.is_set()
        assert state.capture_closed.is_set()
        assert track_tab
        return "https://chatgpt.com/c/1", "target-1"

    with patch("gptwake.daemon.trigger_wake", side_effect=activate):
        assert daemon._start_session(state) == "https://chatgpt.com/c/1"
    assert state.engine_state == "paused"
    assert state.session_target == "target-1"


@pytest.mark.parametrize("end_status", ["inactive", "closed"])
def test_worker_restarts_capture_when_voice_ends_or_tab_closes(end_status):
    import threading
    import time

    from gptwake import daemon

    state = daemon.DaemonState(port=8765, stop_event=Event())
    voice_ended = Event()
    resumed = Event()
    calls = []

    class FakeEngine:
        def __init__(self, **kwargs):
            pass

        def run_loop(self, stop_event, on_wake):
            calls.append(len(calls))
            if len(calls) == 1:
                return on_wake(0.9)
            resumed.set()
            stop_event.wait(timeout=2)
            return False

    def session_status(port, target, *, auto_end):
        assert target == "target-1"
        return end_status if voice_ended.is_set() else "active"

    with (
        patch("gptwake.engine.WakeWordEngine", FakeEngine),
        patch("gptwake.daemon.trigger_wake", return_value=("https://chatgpt.com", "target-1")),
        patch("gptwake.daemon.voice_session_status", side_effect=session_status),
    ):
        worker = threading.Thread(target=daemon._engine_worker, args=(state,))
        worker.start()
        deadline = time.monotonic() + 3
        while state.engine_state != "paused" and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            assert state.engine_state == "paused"
            assert state.capture_closed.is_set()
            assert not resumed.wait(0.3)
            assert calls == [0]
            voice_ended.set()
            assert resumed.wait(2)
            assert calls == [0, 1]
        finally:
            state.stop_event.set()
            state.capture_stop.set()
            worker.join(timeout=3)
    assert not worker.is_alive()


def test_worker_recovers_after_chat_tab_status_stays_unknown():
    import threading
    import time

    from gptwake import daemon

    state = daemon.DaemonState(port=8765, stop_event=Event())
    resumed = Event()
    calls = []

    class FakeEngine:
        def __init__(self, **kwargs):
            pass

        def run_loop(self, stop_event, on_wake):
            calls.append(len(calls))
            if len(calls) == 1:
                return on_wake(0.9)
            resumed.set()
            stop_event.wait(timeout=3)
            return False

    with (
        patch("gptwake.engine.WakeWordEngine", FakeEngine),
        patch("gptwake.daemon.trigger_wake", return_value=("https://chatgpt.com", "target-1")),
        patch("gptwake.daemon.voice_session_status", return_value="unknown"),
    ):
        worker = threading.Thread(target=daemon._engine_worker, args=(state,))
        worker.start()
        deadline = time.monotonic() + 3
        while state.engine_state != "paused" and time.monotonic() < deadline:
            time.sleep(0.01)
        try:
            assert state.engine_state == "paused"
            assert resumed.wait(4)
            assert calls == [0, 1]
        finally:
            state.stop_event.set()
            state.capture_stop.set()
            worker.join(timeout=3)
    assert not worker.is_alive()


def test_dashboard_starts_without_loading_model_and_toggles_capture(tmp_path, monkeypatch):
    from threading import Thread

    from fastapi.testclient import TestClient

    from gptwake import config, daemon

    monkeypatch.setattr(config, "get_config_file", lambda: tmp_path / "config.json")
    state = daemon.DaemonState(port=8765, stop_event=Event(), engine_enabled=False)
    client = TestClient(daemon.create_app(state))
    loaded = Event()
    listening = Event()

    class FakeEngine:
        def __init__(self, **kwargs):
            loaded.set()

        def run_loop(self, stop_event, on_wake):
            listening.set()
            stop_event.wait(3)
            return False

    with patch("gptwake.engine.WakeWordEngine", FakeEngine):
        worker = Thread(target=daemon._engine_worker, args=(state,))
        worker.start()
        try:
            assert client.get("/").status_code == 200
            status = client.get("/status").json()
            assert not status["engine_enabled"]
            assert status["engine_state"] == "disabled"
            assert client.post("/api/model", json={"model": "bcresnet3-distilled"}).is_success
            assert not loaded.wait(0.3)
            assert state.capture_closed.is_set()

            assert client.post("/api/engine", json={"enabled": True}).is_success
            assert listening.wait(3)
            assert client.get("/status").json()["active_model"] == "bcresnet3-distilled"

            assert client.post("/api/engine", json={"enabled": False}).is_success
            assert state.capture_closed.wait(3)
            assert client.get("/status").json()["engine_state"] == "disabled"
        finally:
            state.stop_event.set()
            state.capture_stop.set()
            worker.join(timeout=3)
    assert not worker.is_alive()


def test_background_tab_is_created_without_activation():
    from unittest.mock import MagicMock

    from gptwake import browser

    page = MagicMock()
    page_cdp = page.context.new_cdp_session.return_value
    page_cdp.send.return_value = {"targetInfo": {"targetId": "new-tab"}}
    session = MagicMock()
    session.send.return_value = {"targetId": "new-tab"}
    remote = MagicMock()
    remote.new_browser_cdp_session.return_value = session
    remote.contexts = [MagicMock(pages=[page])]

    created, target = browser._open_background_page(remote)

    assert created is page
    assert target == "new-tab"
    session.send.assert_called_once_with(
        "Target.createTarget", {"url": "about:blank", "background": True}
    )
    page.bring_to_front.assert_not_called()


def test_first_background_window_is_minimized():
    from unittest.mock import MagicMock, call

    from gptwake import browser

    page = MagicMock()
    page.context.new_cdp_session.return_value.send.return_value = {
        "targetInfo": {"targetId": "first-tab"}
    }
    remote = MagicMock()
    cdp = remote.new_browser_cdp_session.return_value
    cdp.send.side_effect = [
        {"targetId": "first-tab"},
        {"windowId": 1, "bounds": {"windowState": "normal"}},
        {},
    ]
    with patch("gptwake.browser._all_pages", side_effect=[[], [page]]):
        assert browser._open_background_page(remote) == (page, "first-tab")

    assert cdp.send.call_args_list == [
        call(
            "Target.createTarget",
            {
                "url": "about:blank",
                "background": True,
                "newWindow": True,
                "windowState": "minimized",
            },
        ),
        call("Browser.getWindowForTarget", {"targetId": "first-tab"}),
        call("Browser.setWindowBounds", {"windowId": 1, "bounds": {"windowState": "minimized"}}),
    ]


def test_target_closes_when_browser_endpoint_is_gone():
    import httpx

    from gptwake import browser

    with patch("gptwake.browser.httpx.get", side_effect=httpx.ConnectError("Connection refused")):
        assert browser.voice_session_status(9222, "closed-tab") == "closed"

    with patch("gptwake.browser.httpx.get", side_effect=httpx.ReadTimeout("Still waiting")):
        assert browser.voice_session_status(9222, "open-tab") == "unknown"


def test_switch_model_after_voice_ends_and_keep_separate_thresholds(tmp_path, monkeypatch):
    from queue import Empty, Queue
    from threading import Thread

    from fastapi.testclient import TestClient

    from gptwake import config, daemon

    old = config.DEFAULT_MODEL
    new = "bcresnet3-distilled"
    monkeypatch.setattr(config, "get_config_file", lambda: tmp_path / "config.json")
    config.save_config(config.GPTWakeConfig(threshold=0.81))
    state = daemon.DaemonState(port=8765, stop_event=Event())
    client = TestClient(daemon.create_app(state))
    voice_ended = Event()
    voice_started = Event()
    stream_started = Queue()
    loaded = []

    class FakeEngine:
        def __init__(self, *, model, threshold, **kwargs):
            loaded.append(model)
            self.model = model
            self.threshold = threshold

        def run_loop(self, stop_event, on_wake):
            stream_started.put((self.model, self.threshold))
            if len(loaded) == 1:
                return on_wake(0.9)
            stop_event.wait(timeout=3)
            return False

    def trigger_wake(*, track_tab):
        assert track_tab
        assert state.capture_closed.is_set()
        voice_started.set()
        return "https://chatgpt.com", "target-1"

    with (
        patch("gptwake.engine.WakeWordEngine", FakeEngine),
        patch("gptwake.daemon.trigger_wake", side_effect=trigger_wake),
        patch(
            "gptwake.daemon.voice_session_status",
            side_effect=lambda *_, **_kwargs: "closed" if voice_ended.is_set() else "active",
        ),
    ):
        worker = Thread(target=daemon._engine_worker, args=(state,))
        worker.start()
        try:
            assert stream_started.get(timeout=3) == (old, 0.81)
            assert voice_started.wait(3)
            assert client.post("/api/model", json={"model": "unknown"}).status_code == 400
            response = client.post("/api/model", json={"model": new})
            assert response.json() == {"model": new, "active_model": old, "deferred": True}
            assert config.load_config().threshold == config.model_default_threshold(new)
            assert (
                client.post("/api/threshold", json={"threshold": 0.93, "model": old}).status_code
                == 409
            )
            assert client.post("/api/threshold", json={"threshold": 0.93, "model": new}).json() == {
                "threshold": 0.93,
                "applied_live": False,
            }
            with pytest.raises(Empty):
                stream_started.get(timeout=0.35)
            assert loaded == [old]
            voice_ended.set()
            assert stream_started.get(timeout=3) == (new, 0.93)
            assert client.post("/api/model", json={"model": old}).status_code == 200
            assert stream_started.get(timeout=3) == (old, 0.81)
            assert client.post("/api/model", json={"model": new}).status_code == 200
            assert stream_started.get(timeout=3) == (new, 0.93)
            response = client.post(
                "/api/threshold", json={"threshold": 0.0, "use_default": True, "model": new}
            )
            assert response.json() == {
                "threshold": config.model_default_threshold(new),
                "applied_live": True,
            }
            assert config.load_config().model_thresholds == {old: 0.81}
        finally:
            state.stop_event.set()
            state.capture_stop.set()
            worker.join(timeout=3)
    assert not worker.is_alive()


def test_failed_model_change_resumes_previous_detector(tmp_path, monkeypatch):
    from queue import Queue
    from threading import Thread

    from fastapi.testclient import TestClient

    from gptwake import config, daemon

    monkeypatch.setattr(config, "get_config_file", lambda: tmp_path / "config.json")
    config.save_config(config.GPTWakeConfig(threshold=0.81))
    state = daemon.DaemonState(port=8765, stop_event=Event())
    client = TestClient(daemon.create_app(state))
    stream_started = Queue()

    class FakeEngine:
        def __init__(self, *, model, threshold, **kwargs):
            if model != config.DEFAULT_MODEL:
                raise ValueError("Invalid weights")
            self.threshold = threshold

        def run_loop(self, stop_event, on_wake):
            stream_started.put(self.threshold)
            stop_event.wait(timeout=3)
            return False

    with patch("gptwake.engine.WakeWordEngine", FakeEngine):
        worker = Thread(target=daemon._engine_worker, args=(state,))
        worker.start()
        try:
            assert stream_started.get(timeout=3) == 0.81
            assert (
                client.post("/api/model", json={"model": "bcresnet3-distilled"}).status_code == 200
            )
            assert stream_started.get(timeout=3) == 0.81
            assert state.active_model == config.DEFAULT_MODEL
            assert config.load_config().model == config.DEFAULT_MODEL
            assert state.engine_state == "listening"
            assert "Invalid weights" in state.engine_error
        finally:
            state.stop_event.set()
            state.capture_stop.set()
            worker.join(timeout=3)
    assert not worker.is_alive()
