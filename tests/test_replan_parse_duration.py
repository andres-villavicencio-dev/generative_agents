"""Re-plan answers in the free-form system prompt's '(duration in minutes: X, minutes left: Y)'
shape (Qwen4, n82 replay): the suffix must not leak into activity names, and a restated schedule
with no clock times must still fill the window instead of stretching the chat line."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reverie", "backend_server"))
from persona.prompt_template.run_gpt_prompt import parse_revised_schedule

PROMPT = ("Revise Sam Moore's schedule from 12:00 to 15:00 accordingly (it has to end by 15:00). \n"
          "The revised schedule:\n"
          "12:00 ~ 12:05 -- have lunch at Hobbs Cafe\n"
          "12:05 ~ 12:12 -- have lunch at Hobbs Cafe (conversing with Rafael)\n"
          "12:12 ~")


def test_suffix_stripped_from_timed_lines():
  resp = ("1) 12:00 ~ 12:05 -- have lunch at Hobbs Cafe (duration in minutes: 5, minutes left: 175)\n"
          "2) 12:05 ~ 12:12 -- have lunch at Hobbs Cafe (conversing with Rafael) (duration in minutes: 7, minutes left: 168)\n"
          "3) 12:12 ~ 12:30 -- Walk around Johnson Park and compare photos (duration in minutes: 18, minutes left: 150)\n"
          "4) 12:30 ~ 15:00 -- read a book at Hobbs Cafe (duration in minutes: 150, minutes left: 0)\n")
  out = parse_revised_schedule(PROMPT, resp)
  assert out[-2:] == [["Walk around Johnson Park and compare photos", 18], ["read a book at Hobbs Cafe", 150]]
  assert sum(d for _, d in out) == 180
  assert not any("duration" in a for a, _ in out)


def test_untimed_restatement_placed_by_minutes_left():
  resp = ("1) have lunch at Hobbs Cafe (duration in minutes: 5, minutes left: 175)\n"
          "2) have lunch at Hobbs Cafe (conversing with Rafael) (duration in minutes: 7, minutes left: 168)\n"
          "3) have lunch at Hobbs Cafe (paying) (duration in minutes: 8, minutes left: 160)\n"
          "4) walk to Johnson Park (duration in minutes: 40, minutes left: 120)\n"
          "5) read a book at the park (duration in minutes: 120, minutes left: 0)\n")
  out = parse_revised_schedule(PROMPT, resp)
  assert out == [["have lunch at Hobbs Cafe", 5], ["have lunch at Hobbs Cafe (conversing with Rafael)", 7],
                 ["have lunch at Hobbs Cafe (paying)", 8], ["walk to Johnson Park", 40],
                 ["read a book at the park", 120]]


def test_continuation_still_works():
  out = parse_revised_schedule(PROMPT, "12:40 -- walk to the park\n12:40 ~ 15:00 -- read a book")
  assert out[-2:] == [["walk to the park", 28], ["read a book", 140]]
