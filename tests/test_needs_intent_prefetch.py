"""Needs-model prefetch: the answer is asked for as soon as a new action is known
and reused by the serial pass — same answer, exactly one request."""
import json
import sys
import time
import types
import urllib.request

sys.path.insert(0, "reverie/backend_server")
import needs_env as N  # noqa: E402


class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Persona:
    def __init__(self):
        self.name = "Isabella Rodriguez"
        self.scratch = types.SimpleNamespace(needs={"hunger": 50.0},
                                            act_address="Isabella Rodriguez's room")


ADDR = "Isabella Rodriguez's room"


def _install(monkeypatch, delay=0.2):
    """Replace the HTTP call with a slow fake that always answers 'eat'."""
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(json.loads(req.data)["state"]["situation"])
        time.sleep(delay)
        return _Resp({"answers": {"need": {"probabilities": {"a": 0.9, "b": 0.1},
                                           "legend": {"a": "eat", "b": "sleep"}}}})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # Earlier suites may have left USE_LAYA=False behind; these tests need it on.
    monkeypatch.setattr(N, "USE_LAYA", True)
    monkeypatch.setattr(N, "PREFETCH", True)
    N._intent_cache.clear()
    N._intent_inflight.clear()
    return calls


def _wait_cached(desc):
    for _ in range(100):
        if (desc[:200], ADDR[:120]) in N._intent_cache:
            return True
        time.sleep(0.02)
    return False


def test_prefetch_does_not_block_and_the_answer_is_reused(monkeypatch):
    calls = _install(monkeypatch)
    t = time.time()
    N.prefetch_intent(_Persona(), "eating breakfast (oatmeal)")
    assert time.time() - t < 0.05, "prefetch must return without waiting"
    slug = N.laya_intent(_Persona(), "eating breakfast (oatmeal)", ADDR)
    assert slug == "eat"
    assert len(calls) == 1, "the waiting caller must reuse the in-flight request"


def test_a_later_call_sends_no_second_request(monkeypatch):
    calls = _install(monkeypatch, delay=0.02)
    p = _Persona()
    N.prefetch_intent(p, "eating breakfast (oatmeal)")
    assert _wait_cached("eating breakfast (oatmeal)")
    assert N.laya_intent(p, "eating breakfast (oatmeal)", ADDR) == "eat"
    assert N.get_intent(p, "eating breakfast (oatmeal)", ADDR) == ("eat", "laya")
    assert len(calls) == 1


def test_same_action_asked_once(monkeypatch):
    calls = _install(monkeypatch, delay=0.05)
    for _ in range(5):
        N.prefetch_intent(_Persona(), "eating breakfast (oatmeal)")
        time.sleep(0.01)
    assert _wait_cached("eating breakfast (oatmeal)")
    time.sleep(0.1)
    assert len(calls) == 1


def test_switch_off_asks_when_needed_as_before(monkeypatch):
    calls = _install(monkeypatch, delay=0.01)
    monkeypatch.setattr(N, "PREFETCH", False)
    N.prefetch_intent(_Persona(), "eating breakfast (oatmeal)")
    time.sleep(0.05)
    assert calls == [], "nothing is asked when the feature is off"
    assert N.laya_intent(_Persona(), "eating breakfast (oatmeal)", ADDR) == "eat"
    assert len(calls) == 1


def test_failed_prefetch_falls_back_like_a_failed_request(monkeypatch):
    def boom(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    N._intent_cache.clear()
    N._intent_inflight.clear()
    p = _Persona()
    N.prefetch_intent(p, "staring at the wall quietly")
    assert N.laya_intent(p, "staring at the wall quietly", ADDR) is None
    assert N.get_intent(p, "staring at the wall quietly", ADDR) == ("none", "keyword")
