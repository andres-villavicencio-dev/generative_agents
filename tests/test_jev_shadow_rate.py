"""GA_JEV_LAYA_SHADOW_RATE caps how many shadow (telemetry-only) laya calls are
sent per second; the rest are skipped and counted. Default (unset/0) is unlimited."""
import importlib
import sys
import time

sys.path.insert(0, "reverie/backend_server")
from persona.prompt_template import jev_scoring as J  # noqa: E402


def _reload_with(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("GA_JEV_LAYA_SHADOW_RATE", raising=False)
    else:
        monkeypatch.setenv("GA_JEV_LAYA_SHADOW_RATE", value)
    mod = importlib.reload(J)
    mod._shadow_next_ok = 0.0
    mod._jev_stats.pop("shadow_skipped", None)
    return mod


def _fire(mod, n):
    ran = []
    for _ in range(n):
        mod._shadow(lambda: ran.append(1))
    time.sleep(0.05)  # the worker threads are daemon threads
    return ran


def test_default_is_unlimited(monkeypatch):
    mod = _reload_with(monkeypatch, None)
    assert mod.SHADOW_RATE == 0
    assert len(_fire(mod, 12)) == 12
    assert "shadow_skipped" not in mod._jev_stats


def test_rate_caps_calls_per_second(monkeypatch):
    mod = _reload_with(monkeypatch, "5")
    # 5/s => one call every 0.2 s; 12 calls fired at once => 1 runs, 11 skipped.
    assert len(_fire(mod, 12)) == 1
    assert mod._jev_stats["shadow_skipped"] == 11


def test_budget_refills_over_time(monkeypatch):
    mod = _reload_with(monkeypatch, "20")
    assert len(_fire(mod, 3)) == 1
    time.sleep(0.06)  # 20/s => 0.05 s per call: one more fits
    assert len(_fire(mod, 3)) == 1
    assert mod._jev_stats["shadow_skipped"] == 4


def test_skipped_count_reaches_the_stats_snapshot(monkeypatch):
    mod = _reload_with(monkeypatch, "0.0001")
    _fire(mod, 2)
    assert mod.jev_stats_snapshot()["shadow_skipped"] == 1
