"""Heavy model on the decisions, bulk work on the fast lane (n82: Qwen4 was saturated by task
decomposition and commitment extraction while every choice stayed on the 2B)."""
import importlib, os, re, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "reverie", "backend_server"))
PT = os.path.join(ROOT, "reverie", "backend_server", "persona", "prompt_template")


def _routes(monkeypatch, **env):
  for k in ("GA_PLANNING_MODEL", "GA_DECISION_MODEL", "GA_DECOMP_MODEL", "GA_COMMITMENT_MODEL"):
    monkeypatch.delenv(k, raising=False)
  monkeypatch.setenv("GA_CHAT_MODEL", "fast-2b")
  for k, v in env.items():
    monkeypatch.setenv(k, v)
  import persona.prompt_template.gpt_structure as gs
  return importlib.reload(gs)


def test_decision_lane_follows_the_planner(monkeypatch):
  gs = _routes(monkeypatch, GA_PLANNING_MODEL="qwen4-35b-a3b")
  assert gs._resolve_model("decision")[0] == "qwen4-35b-a3b"
  assert gs._resolve_model("planning")[0] == "qwen4-35b-a3b"
  assert gs._resolve_model("decomp")[0] == "fast-2b"
  assert gs._resolve_model("commitments")[0] == "fast-2b"
  assert gs._resolve_model("decision")[1] == 8192


def test_lanes_are_individually_overridable(monkeypatch):
  gs = _routes(monkeypatch, GA_PLANNING_MODEL="qwen4-35b-a3b", GA_DECISION_MODEL="fast-2b",
               GA_DECOMP_MODEL="qwen4-35b-a3b")
  assert gs._resolve_model("decision")[0] == "fast-2b"
  assert gs._resolve_model("decomp")[0] == "qwen4-35b-a3b"


def test_defaults_without_planner_are_all_fast(monkeypatch):
  gs = _routes(monkeypatch)
  assert {gs._resolve_model(h)[0] for h in ("planning", "decision", "decomp", "commitments", None)} == {"fast-2b"}


def _func(src, name):
  i = src.index(f"def {name}(")
  j = src.find("\ndef ", i + 1)
  return src[i:j]


def test_call_sites_use_their_lanes():
  src = open(os.path.join(PT, "run_gpt_prompt.py")).read()
  assert 'model_hint="decomp"' in _func(src, "run_gpt_prompt_task_decomp")
  assert 'model_hint="commitments"' in _func(src, "run_gpt_prompt_commitments")
  assert 'model_hint="decision"' in _func(src, "run_gpt_prompt_new_decomp_schedule")
  ch = _func(src, "run_gpt_prompt_choose_activity")
  assert ch.count('model_hint="decision"') == 2          # laya "own" text + the LLM decider
  for f in ("run_gpt_prompt_daily_plan", "run_gpt_prompt_wake_up_hour", "run_gpt_prompt_generate_hourly_schedule"):
    assert 'model_hint="planning"' in _func(src, f)
  assert "free_form=True, model_hint=\"decision\"" in _func(src, "run_gpt_prompt_new_decomp_schedule")


def test_decomp_cache_is_per_sim(monkeypatch, tmp_path):
  monkeypatch.delenv("GA_DECOMP_CACHE_FILE", raising=False)
  monkeypatch.setenv("GA_TRACE_DIR", str(tmp_path))
  import persona.prompt_template.decomp_cache as dc
  dc = importlib.reload(dc)
  assert dc._PATH == os.path.join(str(tmp_path), "decomp_cache.json")
  monkeypatch.setenv("GA_DECOMP_CACHE_FILE", "/x/explicit.json")
  assert importlib.reload(dc)._PATH == "/x/explicit.json"
  monkeypatch.delenv("GA_DECOMP_CACHE_FILE"); monkeypatch.delenv("GA_TRACE_DIR")
  assert importlib.reload(dc)._PATH.endswith("ga_traces/decomp_cache.json")
