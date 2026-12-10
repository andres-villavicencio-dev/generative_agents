"""Short answer shapes for the two heaviest prompts on qwen4-35b-a3b:
task breakdown (v5: 'step (N min)') and schedule revision (v3: new lines, then
'from step N'). Both old shapes must keep working."""
import datetime
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
from persona.prompt_template import run_gpt_prompt as rgp  # noqa: E402


class _Scratch:
  def __init__(self, name):
    self.name = name
    self.curr_time = datetime.datetime(2026, 2, 13, 11, 0)
    self.f_daily_schedule_hourly_org = [["doing civic work at the library", 120],
                                        ["having lunch", 60]]

  def get_str_iss(self):
    return "Age: 28\nInnate traits: organized, curious"

  def get_str_firstname(self):
    return self.name

  def get_f_daily_schedule_hourly_org_index(self):
    return 0


class _Persona:
  def __init__(self, name="Ana"):
    self.name = name
    self.scratch = _Scratch(name)


V5_ANSWER = ("walking to the library (10 min)\n"
             "checking out books at the desk (20 min)\n"
             "shelving returned books (30 min)\n"
             "helping students find sources (30 min)\n"
             "reading at the quiet table (30 min)")
V4_ANSWER = ("Activity: do civic work at the library (total duration in minutes: 120)\n"
             "1) Ana is walking to the library (duration in minutes: 10, minutes left: 110)\n"
             "2) Ana is shelving returned books (duration in minutes: 110, minutes left: 0)")


@pytest.fixture(autouse=True)
def _no_decomp_cache(monkeypatch):
  monkeypatch.setenv("GA_DECOMP_CACHE", "0")


def _backend_dir():
  return os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server")


def _run_decomp(monkeypatch, answer, **env):
  monkeypatch.chdir(_backend_dir())   # prompt files are opened relative to the sim folder
  for key, value in env.items():
    monkeypatch.setenv(key, value)
  seen = {}

  def fake(prompt, gpt_param, repeat, fail_safe, validate, clean, **kwargs):
    seen["prompt"] = prompt
    seen["accepted"] = validate(answer, prompt=prompt)
    return clean(answer, prompt=prompt)

  monkeypatch.setattr(rgp, "safe_generate_response", fake)
  output, extra = rgp.run_gpt_prompt_task_decomp(
      _Persona(), "do civic work at the library", 120)
  seen["output"] = output
  seen["prompt_input"] = extra[3]
  return seen


# ---------- step lines (v5) ----------

def test_short_step_lines():
  assert rgp.parse_short_task_decomp("walk to the library (10 min)\n2. read a chapter (20 minutes)") == \
      [["walk to the library", 10], ["read a chapter", 20]]


def test_short_step_line_without_a_time_prefix():
  assert rgp.parse_short_task_decomp("11:00–11:05 walking over (5 min)") == [["walking over", 5]]


def test_old_and_unusable_answers_are_left_to_other_parsers():
  assert rgp.parse_short_task_decomp(
      "1) Ana is walking (duration in minutes: 5, minutes left: 115)") == []
  assert rgp.parse_short_task_decomp("walk (10 min)\nBecause I said so") == []
  assert rgp.parse_short_task_decomp("") == []


def test_task_breakdown_prompt_and_answer_v5(monkeypatch):
  seen = _run_decomp(monkeypatch, V5_ANSWER)
  assert seen["accepted"] is True
  assert "Answer with one step per line" in seen["prompt"]
  assert "FORMAT EXAMPLE" not in seen["prompt"]
  assert seen["prompt"].count("(total duration in minutes: 120)") == 1
  assert seen["output"] == [
      ["do civic work at the library (walking to the library)", 10],
      ["do civic work at the library (checking out books at the desk)", 20],
      ["do civic work at the library (shelving returned books)", 30],
      ["do civic work at the library (helping students find sources)", 30],
      ["do civic work at the library (reading at the quiet table)", 30]]


def test_task_breakdown_odd_lengths_are_rounded_and_padded(monkeypatch):
  seen = _run_decomp(monkeypatch, "walking over (67 min)\nreading (53 min)", GA_TASK_DECOMP_V5="0")
  # v4 prompt on purpose: the short reader must accept the answer under either prompt
  assert seen["output"] == [
      ["do civic work at the library (walking over)", 65],
      ["do civic work at the library (reading)", 55]]


def test_task_breakdown_old_prompt_and_answer_still_work(monkeypatch):
  seen = _run_decomp(monkeypatch, V4_ANSWER, GA_TASK_DECOMP_V5="0")
  assert seen["accepted"] is True
  assert "FORMAT EXAMPLE ONLY" in seen["prompt"]
  assert seen["output"] == [
      ["do civic work at the library (walking to the library)", 10],
      ["do civic work at the library (shelving returned books)", 110]]


# ---------- schedule revision (v3) ----------

MAIN = [["take a lunch break (making a sandwich)", 30],
       ["take a lunch break (eating)", 30],
       ["work on the painting", 60],
       ["take a break (walking in the park)", 30],
       ["work on the painting", 60]]
FIXED = [["take a lunch break (making a sandwich)", 30],
         ["chatting with Maria about the test run", 20]]
WINDOW = (datetime.datetime(2022, 10, 31, 12, 0), datetime.datetime(2022, 10, 31, 16, 0))


def _run_revision(monkeypatch, answer, **env):
  monkeypatch.chdir(_backend_dir())   # prompt files are opened relative to the sim folder
  for key, value in env.items():
    monkeypatch.setenv(key, value)
  seen = {}

  def fake(prompt, gpt_param, repeat, fail_safe, validate, clean, **kwargs):
    seen["prompt"] = prompt
    seen["accepted"] = validate(answer, prompt=prompt)
    return clean(answer, prompt=prompt)

  monkeypatch.setattr(rgp, "safe_generate_response", fake)
  output, extra = rgp.run_gpt_prompt_new_decomp_schedule(
      _Persona("Jeanne"), [list(a) for a in MAIN], [list(a) for a in FIXED], WINDOW[0], WINDOW[1],
      # copies: the sim's own fail-safe builder trims the lists it is given
      "chatting with Maria about the test run", 20)
  seen["output"] = output
  seen["prompt_input"] = extra[3]
  return seen


def _v3_prompt(monkeypatch):
  return _run_revision(monkeypatch, "from step 3", GA_SCHED_REWRITE_V3="1")["prompt"]


def test_revision_prompt_v3(monkeypatch):
  seen = _run_revision(monkeypatch, "from step 3")
  prompt = seen["prompt"]
  assert "#1 take a lunch break (making a sandwich) (30 min)" in prompt
  assert "#3 work on the painting (60 min)" in prompt
  assert "#3 13:00" not in prompt          # the plan is listed without clock times
  assert "schedule from 12:00 to 16:00 accordingly" in prompt
  assert rgp._REVISED_FIXED_MARK in prompt
  assert "12:30 ~ 12:50 -- chatting with Maria about the test run" in prompt
  assert "free from 12:50 until 16:00" in prompt
  assert "~\n" not in prompt.split(rgp._REVISED_FIXED_MARK)[-1]   # no dangling time
  assert len(seen["prompt_input"]) == 14 and seen["prompt_input"][-1] == "12:50"


FIXED_OUT = [["take a lunch break (making a sandwich)", 30],
             ["chatting with Maria about the test run", 20]]


def test_new_activity_then_resume(monkeypatch):
  seen = _run_revision(
      monkeypatch,
      "12:50 ~ 13:20 -- take a lunch break (eating)\nfrom step 3")
  assert seen["accepted"] is True
  assert seen["output"] == FIXED_OUT + [["take a lunch break (eating)", 30],
                                        ["work on the painting", 60],
                                        ["take a break (walking in the park)", 30],
                                        ["work on the painting", 70]]


def test_resume_alone_drops_steps_to_make_room(monkeypatch):
  prompt = _v3_prompt(monkeypatch)
  out = rgp.parse_revision_resume(prompt, "from step 3")
  assert out == FIXED_OUT + [["work on the painting", 60],
                             ["take a break (walking in the park)", 30],
                             ["work on the painting", 100]]
  assert sum(d for _, d in out) == 240


def test_resume_line_wordings_and_continuation_lines(monkeypatch):
  prompt = _v3_prompt(monkeypatch)
  want = FIXED_OUT + [["take a lunch break (eating)", 30], ["work on the painting", 60],
                      ["take a break (walking in the park)", 30], ["work on the painting", 70]]
  assert rgp.parse_revision_resume(prompt, "13:20 -- take a lunch break (eating)\nthen continue with step 3") == want
  assert rgp.parse_revision_resume(prompt, "12:50 ~ 13:20 -- take a lunch break (eating)\nfrom step #3 onward") == want


def test_gap_before_the_first_new_activity(monkeypatch):
  prompt = _v3_prompt(monkeypatch)
  out = rgp.parse_revision_resume(prompt, "13:10 ~ 13:40 -- taking a nap\nfrom step 3")
  assert out[:2] == FIXED_OUT         # the fixed part is never stretched
  assert out[2] == ["taking a nap", 50]       # 12:50 to 13:40
  # 140 minutes are left for three steps of 60+30+60: all three are kept and
  # shortened by 5 each (55, 25, 55); the final step gets the 5 spare minutes
  assert [d for _, d in out[3:]] == [55, 25, 60]
  assert sum(d for _, d in out) == 240


def test_long_original_steps_are_compressed_to_fit(monkeypatch):
  prompt = _v3_prompt(monkeypatch)
  out = rgp.parse_revision_resume(prompt, "12:50 ~ 13:55 -- taking a long nap\nfrom step 3")
  assert [a for a, _ in out[3:]] == ["work on the painting", "take a break (walking in the park)",
                                    "work on the painting"]
  assert [d for _, d in out[3:]] == [50, 20, 55]   # 125 minutes for three steps of 60+30+60
  assert sum(d for _, d in out) == 240


def test_odd_step_lengths_cannot_loop_forever(monkeypatch):
  monkeypatch.chdir(_backend_dir())
  main = [["take a lunch break (making a sandwich)", 30], ["take a lunch break (eating)", 8],
          ["work on the painting", 60]]
  fixed = [["take a lunch break (making a sandwich)", 30], ["chatting with Maria about the test run", 20]]
  seen = {}

  def fake(prompt, *args, **kwargs):
    seen["prompt"] = prompt
    return []

  monkeypatch.setattr(rgp, "safe_generate_response", fake)
  rgp.run_gpt_prompt_new_decomp_schedule(
      _Persona("Jeanne"), main, fixed, WINDOW[0], WINDOW[1], "chatting with Maria about the test run", 20)
  # 20 minutes are left for kept steps of 8 and 60 minutes: both shrink to 5, and
  # the final step gets the 10 spare minutes. Before the fix the 8-minute step
  # never changed and this call never returned.
  out = rgp.parse_revision_resume(seen["prompt"], "12:50 ~ 15:40 -- taking a nap\nfrom step 2")
  assert [d for _, d in out[3:]] == [5, 15]
  assert sum(d for _, d in out) == 240


def test_nothing_usable_is_rejected(monkeypatch):
  prompt = _v3_prompt(monkeypatch)
  assert rgp.parse_revision_resume(prompt, "I am not sure.") == []
  assert rgp.parse_revision_resume(prompt, "from step 9") == []   # fixed part only
  assert _run_revision(monkeypatch, "I am not sure.")["accepted"] is False


def test_old_prompt_shape_when_the_switch_is_off(monkeypatch):
  seen = _run_revision(monkeypatch, "x", GA_SCHED_REWRITE_V3="0")
  assert "The revised schedule:" in seen["prompt"]
  assert seen["prompt"].rstrip().endswith("12:50 ~")
  assert "#1 " not in seen["prompt"]
