import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
import persona.cognitive_modules.plan as plan

ORDER = ["bladder", "hygiene", "hunger", "energy", "hydration"]


def test_thirst_beats_hygiene_at_the_same_level():
  """n78: thirst was last in a fixed order, so a low hygiene (zero = 'shunned')
  took the slot while the agent dehydrated (zero = clinic, $8)."""
  needs = {"hygiene": 15, "hydration": 15, "hunger": 60, "bladder": 60, "energy": 60}
  assert plan.most_urgent_need(needs, 20, ORDER) == "hydration"


def test_the_need_closest_to_zero_in_time_wins():
  # bladder drops 12/h, hydration 8/h: 18 bladder (1.5 h) beats 15 hydration (1.9 h)
  assert plan.most_urgent_need({"bladder": 18, "hydration": 15}, 20, ORDER) == "bladder"
  # hunger drops 5/h: 4 hunger (0.8 h) beats 15 hydration
  assert plan.most_urgent_need({"hunger": 4, "hydration": 15}, 20, ORDER) == "hunger"


def test_nothing_critical():
  assert plan.most_urgent_need({"hydration": 40, "hunger": 25}, 20, ORDER) is None


def test_single_critical_need():
  assert plan.most_urgent_need({"hydration": 10, "hunger": 80}, 20, ORDER) == "hydration"
