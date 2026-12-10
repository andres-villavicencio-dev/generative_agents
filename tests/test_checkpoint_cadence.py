"""GA_CHECKPOINT_EVERY (reverie.py checkpoint cadence) parsing.

Run each case in a subprocess: the constant is read at import time, so an
in-process reload would leak env between cases.
"""
import os
import subprocess
import sys

BACKEND = os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server")
PROBE = "import reverie; print(reverie.CHECKPOINT_EVERY)"


def _run(env_value=None):
    env = dict(os.environ)
    env.pop("GA_CHECKPOINT_EVERY", None)
    if env_value is not None:
        env["GA_CHECKPOINT_EVERY"] = env_value
    out = subprocess.run([sys.executable, "-c", PROBE],
                         capture_output=True, text=True, env=env,
                         cwd=BACKEND, timeout=60)
    assert out.returncode == 0, f"probe failed: {out.stderr[-400:]}"
    return int(out.stdout.strip().splitlines()[-1])


def test_default_is_360():
    assert _run() == 360


def test_env_shortens_cadence():
    assert _run("60") == 60


def test_env_zero_floored_to_one():
    assert _run("0") == 1


def test_env_empty_falls_back():
    assert _run("") == 360


def test_env_garbage_falls_back():
    assert _run("every hour please") == 360