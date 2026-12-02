"""Dishes agents cook are food (n78: 248 meals cooked, 107 eaten, only "eating" matched, eaten at
action start rather than on arrival, and the needs engine never counted them)."""
import datetime, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
os.environ["GA_NEEDS_LOG"] = "0"
import needs_env as N
import persona.prompt_template.gpt_structure as _gs
_gs.get_embedding = lambda *a, **k: [0.0] * 768
import reverie
from artifact_manager import ArtifactManager, is_eating

NOW = datetime.datetime(2023, 2, 13, 12, 0)
HOME = "the Ville:Lin family's house:kitchen"


def test_eat_phrasings_match_and_cooking_does_not():
  for d in ("eat breakfast", "have lunch", "having a quick snack", "eating dinner @ x:y:z",
            "grab a bite at home", "enjoy a light supper", "lunch break", "cook and eat dinner"):
    assert is_eating(d), d
  for d in ("prepare dinner for the family", "cooking breakfast", "make lunch for John",
            "serve meals at the counter", "shopping for dinner ingredients", "reading a book", "paint"):
    assert not is_eating(d), d


def test_match_interaction_uses_eating_matcher(tmp_path):
  m = ArtifactManager(str(tmp_path))
  assert m.match_interaction("have lunch") == ["meal"]
  assert m.match_interaction("prepare lunch") is None
  assert m.match_interaction("reading a novel") == ["book", "letter"]


def _meal(m, loc, aid="artifact_001"):
  m.artifacts[aid] = {"id": aid, "type": "meal", "name": "Stew", "creator": "John Lin",
                      "location": loc, "is_consumable": True, "consumed_by": None}


def test_find_nearby_same_room_then_building(tmp_path):
  m = ArtifactManager(str(tmp_path))
  _meal(m, HOME + ":cooking area")
  assert [a["id"] for a in m.find_nearby(HOME + ":kitchen table", ["meal"])] == ["artifact_001"]
  assert m.find_nearby("the Ville:Lin family's house:living room:sofa", ["meal"])   # same building
  assert m.find_nearby("the Ville:Hobbs Cafe:cafe:table", ["meal"]) == []
  m.artifacts["artifact_001"]["consumed_by"] = "Mei Lin"
  assert m.find_nearby(HOME + ":cooking area", ["meal"]) == []


def _server(tmp_path, monkeypatch):
  import persona.prompt_template.run_gpt_prompt as rgp
  monkeypatch.setattr(rgp, "run_gpt_prompt_artifact_reaction", lambda p, t: "tasty", raising=False)
  srv = types.SimpleNamespace(artifact_manager=ArtifactManager(str(tmp_path)), curr_time=NOW,
                              maze=types.SimpleNamespace(address_tiles={}, tiles=[]))
  sc = types.SimpleNamespace(act_address=HOME + ":kitchen table", needs={"hunger": 10, "hydration": 50},
                             curr_time=NOW, last_meal_consumed=None, _relief_ledger=[])
  p = types.SimpleNamespace(name="Mei Lin", scratch=sc,
                            a_mem=types.SimpleNamespace(is_dup_thought=lambda *a: True))
  return srv, p


def test_dish_eaten_goes_to_the_needs_ledger(tmp_path, monkeypatch):
  srv, p = _server(tmp_path, monkeypatch)
  _meal(srv.artifact_manager, HOME + ":cooking area")
  reverie.ReverieServer.process_artifact_interaction(srv, p, "eat lunch")
  assert srv.artifact_manager.artifacts["artifact_001"]["consumed_by"] == "Mei Lin"
  assert p.scratch._relief_ledger == ["meal"]
  assert p.scratch.last_meal_consumed == NOW               # no fridge meal on top
  if N.ENABLED:
    assert p.scratch.needs["hunger"] == 10                 # hunger comes from apply_relief, not +30 here


def test_one_dish_per_meal_and_not_at_the_cafe(tmp_path, monkeypatch):
  srv, p = _server(tmp_path, monkeypatch)
  _meal(srv.artifact_manager, HOME + ":cooking area")
  p.scratch.last_meal_consumed = NOW - datetime.timedelta(minutes=20)
  reverie.ReverieServer.process_artifact_interaction(srv, p, "have lunch (eating the soup)")
  assert srv.artifact_manager.artifacts["artifact_001"]["consumed_by"] is None
  p.scratch.last_meal_consumed = None
  _meal(srv.artifact_manager, "the Ville:Hobbs Cafe:cafe:counter", "artifact_002")
  p.scratch.act_address = "the Ville:Hobbs Cafe:cafe:table"
  reverie.ReverieServer.process_artifact_interaction(srv, p, "have lunch")
  assert srv.artifact_manager.artifacts["artifact_002"]["consumed_by"] is None


def _relief_persona(intent_desc):
  sc = types.SimpleNamespace(needs={"hunger": 10, "hydration": 50}, act_address=HOME + ":kitchen table",
                             curr_tile=(0, 0), chatting_with=None, _relief_ledger=["meal"])
  p = types.SimpleNamespace(name="Mei Lin", scratch=sc)
  maze = types.SimpleNamespace(access_tile=lambda t: {"sector": "x", "arena": "living room", "game_object": "sofa"})
  return p, maze


def test_needs_engine_counts_a_dish(monkeypatch):
  monkeypatch.setattr(N, "USE_LAYA", False)
  p, m = _relief_persona("")
  out = N.apply_relief(p, m, "eat lunch", NOW)
  assert out.get("hunger") == 50 and p.scratch.needs["hunger"] == 60


def test_dish_counts_even_when_intent_is_not_eat(monkeypatch):
  monkeypatch.setattr(N, "USE_LAYA", False)
  p, m = _relief_persona("")
  out = N.apply_relief(p, m, "chatting with friends at the table", NOW)   # keyword intent: socialize
  assert out.get("hunger") == 50


def test_arrival_hook_runs_before_consumption():
  src = open(reverie.__file__).read()
  for anchor in ("self._artifact_on_arrival(persona, _pend)\n",
                 "self._artifact_on_arrival(persona, curr_act_description)\n"):
    i = src.index(anchor)
    assert src.index("self.consume_resources_for_action", i) - i < 200
  assert "self.process_artifact_interaction(persona, curr_act_description)" not in src
