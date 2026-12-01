"""n78: the backend read environment/<step>.json while the driver was still
writing it, the read failed silently, and the step ran on the previous
positions (1,536 one-step jumps; agents at a sink got no water)."""
import json, os, re, sys
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import headless_driver


def test_driver_never_exposes_a_partial_file(tmp_path, monkeypatch):
  monkeypatch.setattr(headless_driver, "STORAGE", str(tmp_path))
  seen = []
  real_open = open

  def spy_open(path, mode="r", *a, **k):
    seen.append((str(path), mode))
    return real_open(path, mode, *a, **k)

  monkeypatch.setattr("builtins.open", spy_open)
  headless_driver.write_environment("sim", 7, {"Jeanne Love": [33, 135]})
  final = tmp_path / "sim" / "environment" / "7.json"
  assert json.loads(final.read_text())["Jeanne Love"]["x"] == 33
  # the final name is never opened for writing: it appears only via rename
  assert not any(p == str(final) and "w" in m for p, m in seen)
  assert not (tmp_path / "sim" / "environment" / "7.json.tmp").exists()


def test_backend_resets_the_read_flag_every_step():
  src = open(os.path.join(ROOT, "reverie", "backend_server", "reverie.py")).read()
  loop = src[src.index('curr_env_file = f"{sim_folder}/environment/{self.step}.json"'):]
  reset = loop.index("env_retrieved = False")
  read = loop.index("new_env = json.load(json_file)")
  assert reset < read


def test_frontend_writer_is_atomic():
  src = open(os.path.join(ROOT, "environment", "frontend_server", "translator", "views.py")).read()
  assert 'os.replace(path + ".tmp", path)' in src
