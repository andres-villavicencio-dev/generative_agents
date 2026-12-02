"""Coffee/tea drunk inside another activity hydrates (n81: 379 coffee/tea actions, only the 61
classified as "drink" restored hydration)."""
import datetime, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
os.environ["GA_NEEDS_LOG"] = "0"
import needs_env as N

NOW = datetime.datetime(2023, 2, 13, 8, 0)


def mk(ledger, obj="cooking area", arena="kitchen"):
  sc = types.SimpleNamespace(needs={"hunger": 30, "hydration": 30, "stimulation": 30}, act_address="w:home:kitchen",
                             curr_tile=(0, 0), chatting_with=None, _relief_ledger=list(ledger))
  p = types.SimpleNamespace(name="Test Person", scratch=sc)
  maze = types.SimpleNamespace(access_tile=lambda t: {"sector": "home", "arena": arena, "game_object": obj})
  return p, maze


def run(desc, ledger, **kw):
  p, m = mk(ledger, **kw)
  N.USE_LAYA = False
  return N.apply_relief(p, m, desc, NOW), p


def test_coffee_with_breakfast_hydrates():
  out, p = run("have breakfast (finishing his coffee)", ["coffee_beans"])
  assert out.get("hydration") == 30 and p.scratch.needs["stimulation"] == 40


def test_tea_without_ledger_hydrates_where_there_is_water():
  out, _ = run("enjoying a latte while reading the paper", [])
  assert out.get("hydration") == 30


def test_tea_without_water_does_not():
  out, _ = run("enjoying a latte while reading the paper", [], obj="bed", arena="bedroom")
  assert "hydration" not in out


def test_making_coffee_for_customers_is_work():
  out, _ = run("make coffee for the customers", ["coffee_beans"], obj="coffee machine", arena="cafe")
  assert "hydration" not in out


def test_no_double_hydration_on_a_drink_action():
  out, _ = run("getting a cup of coffee", ["coffee_beans"])
  assert out.get("hydration") == 30          # drink branch only, once


def test_cooldown_still_applies():
  p, m = mk(["coffee_beans"])
  N.USE_LAYA = False
  N.apply_relief(p, m, "have breakfast (pouring coffee)", NOW)
  p.scratch._relief_ledger = ["coffee_beans"]
  out = N.apply_relief(p, m, "have breakfast (finishing coffee)", NOW + datetime.timedelta(minutes=5))
  assert "hydration" not in out
