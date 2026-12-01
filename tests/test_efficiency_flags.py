import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
import reverie
from persona.cognitive_modules import reflect


def test_server_sleep_defaults_to_zero(monkeypatch):
  monkeypatch.delenv("GA_SERVER_SLEEP", raising=False)
  assert reverie._server_sleep() == 0.0


def test_server_sleep_honours_env(monkeypatch):
  monkeypatch.setenv("GA_SERVER_SLEEP", "0.1")
  assert reverie._server_sleep() == 0.1


def test_step_loop_uses_the_flag():
  src = open(reverie.__file__).read()
  assert "self.server_sleep = _server_sleep()" in src
  assert "time.sleep(self.server_sleep if env_retrieved else max(self.server_sleep, WAIT_POLL_S))" in src


def test_insight_n_defaults_to_three(monkeypatch):
  monkeypatch.delenv("GA_INSIGHT_N", raising=False)
  assert reflect.insight_n() == 3


def test_insight_n_honours_env(monkeypatch):
  monkeypatch.setenv("GA_INSIGHT_N", "5")
  assert reflect.insight_n() == 5


def test_reflection_uses_insight_n():
  src = open(reflect.__file__).read()
  assert "generate_insights_and_evidence(persona, nodes, insight_n())" in src
