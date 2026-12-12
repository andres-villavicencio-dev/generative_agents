"""ga_chat_formats validators must accept BOTH prompt eras:

- v2/v4 task decomp: 'N) task (duration in minutes: X, minutes left: Y)'
- v5 short decomp:   'task (N min)' one per line (list markers tolerated)
- v3 schedule resume: 'from step N' answers with few or no new time lines.

The rule: validate() accepts what the sim's readers accept (these answers are
production-accepted traffic; the SFT builder drops anything the validator
rejects, and slm_v2_eval.py scores students with the same function).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipelines"))
from ga_chat_formats import validate  # noqa: E402

DEC_PROMPT_OLD = "Break down the task. total duration in minutes: 60\n"
DEC_PROMPT_NEW = "Answer with one step per line, 'step (N min)'.\ntotal duration in minutes: 60)\n"


def test_decomp_old_numbered_shape_still_valid():
    ans = ("1) Klaus is reading (duration in minutes: 20, minutes left: 40)\n"
           "2) Klaus is writing (duration in minutes: 40, minutes left: 0)")
    assert validate("run_gpt_prompt_task_decomp", DEC_PROMPT_OLD, ans)[0]


def test_decomp_old_shape_bad_sum_rejected():
    ans = ("1) Klaus is reading (duration in minutes: 20, minutes left: 40)\n"
           "2) Klaus is writing (duration in minutes: 30, minutes left: 0)")
    ok, why = validate("run_gpt_prompt_task_decomp", DEC_PROMPT_OLD, ans)
    assert not ok and why.startswith("sum_")


def test_decomp_new_short_shape_valid():
    ans = ("Turn off alarm and sit up (5 min)\n"
           "Stretch and exercise (10 min)\n"
           "Take a shower (15 min)\n"
           "Read quietly (30 min)")
    assert validate("run_gpt_prompt_task_decomp", DEC_PROMPT_NEW, ans) == (True, "ok")


def test_decomp_new_short_shape_with_number_markers_valid():
    ans = ("1) Turn off alarm (5 min)\n"
           "2) Stretch (10 min)\n"
           "3) Shower (15 min)\n"
           "4) Read (30 min)")
    assert validate("run_gpt_prompt_task_decomp", DEC_PROMPT_NEW, ans) == (True, "ok")


def test_decomp_new_short_shape_bad_sum_rejected():
    ans = ("Turn off alarm (5 min)\nStretch (10 min)")
    ok, why = validate("run_gpt_prompt_task_decomp", DEC_PROMPT_NEW, ans)
    assert not ok and why == "sum_15_vs_60"


def test_decomp_new_shape_prose_preamble_rejected():
    ans = "Let me think about this.\nTurn off alarm (5 min)\nStretch (10 min)"
    ok, why = validate("run_gpt_prompt_task_decomp", DEC_PROMPT_NEW, ans)
    assert not ok and why == "bad_short_line"


def test_sched_full_rewrite_still_valid():
    ans = ("07:00 ~ 08:00 -- eat breakfast\n"
           "08:00 ~ 09:00 -- read a book")
    assert validate("run_gpt_prompt_new_decomp_schedule", "x", ans) == (True, "ok")


def test_sched_resume_only_answer_valid():
    # the ideal v3 answer: name only what changes, then resume
    ans = "07:15 ~ 07:30 -- chat with Klaus\nfrom step 4"
    assert validate("run_gpt_prompt_new_decomp_schedule", "x", ans) == (True, "ok")


def test_sched_resume_line_alone_valid():
    assert validate("run_gpt_prompt_new_decomp_schedule", "x", "from step 2") == (True, "ok")


def test_sched_garbage_still_rejected():
    ok, why = validate("run_gpt_prompt_new_decomp_schedule", "x", "Let me work through this.")
    assert not ok and why == "no_schedule_lines"
