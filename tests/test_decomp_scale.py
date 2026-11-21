import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
import persona.cognitive_modules.plan as plan
import agenda


def decomp(monkeypatch, pieces, duration):
  monkeypatch.setattr(plan, "run_gpt_prompt_task_decomp",
                      lambda p, t, d: ([[f"{t} ({a})", m] for a, m in pieces], None))
  return plan.generate_task_decomp(None, "work on her ethics paper", duration)


def test_long_block_never_gets_a_negative_piece(monkeypatch):
  """n76/n77: 24 five-minute pieces of a 180-min block scaled to 24 x 10 and
  the last piece became -50 min (16 such blocks in n76, 18 in n77)."""
  out = decomp(monkeypatch, [(f"step {i}", 5) for i in range(24)], 180)
  assert sum(d for _, d in out) == 180
  assert all(d >= 5 for _, d in out)


def test_scaled_block_keeps_its_length(monkeypatch):
  for dur in (125, 180, 240, 300, 480, 720):
    out = decomp(monkeypatch, [("a", 15), ("b", 40), ("c", 5), ("d", 60)], dur)
    assert sum(d for _, d in out) == dur and all(d > 0 for _, d in out), (dur, out)


def test_short_block_is_unchanged(monkeypatch):
  out = decomp(monkeypatch, [("a", 20), ("b", 40)], 60)
  assert [d for _, d in out] == [20, 40]


def test_pin_label_does_not_repeat_the_place():
  ev = {"title": "Valentine's Day party at Hobbs Cafe", "place": "Hobbs Cafe"}
  assert agenda._label(ev) == "Valentine's Day party at Hobbs Cafe"
  assert agenda._label({"title": "Brunch", "place": "Hobbs Cafe"}) == "Brunch at Hobbs Cafe"
  assert agenda._label({"title": "Brunch", "place": None}) == "Brunch"
