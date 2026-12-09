"""Decide-to-react answer reading: the few-shot form and qwen4-35b's short form."""
import inspect

from persona.prompt_template import run_gpt_prompt as rgp

parse = rgp.parse_react_choice


def test_short_forms_qwen4_gives():
  assert parse("Option 2") == "2"
  assert parse("option 1") == "1"
  assert parse("Option 3.") == "3"
  assert parse("2") == "2"
  assert parse("1.") == "1"


def test_few_shot_form_unchanged():
  assert parse("Answer: Option 2") == "2"
  assert parse("Reasoning: they conflict. Answer: Option 1") == "1"
  assert parse("Answer: Option 3") == "3"


def test_reasoning_that_names_several_options_uses_the_last():
  text = ("Option 1 would make Sam wait, but Sarah needs the same room. "
          "So Sam should continue. Answer: Option 2")
  assert parse(text) == "2"
  assert parse("Option 1 is wrong; Option 3 fits better") == "3"


def test_unusable_answer_is_rejected():
  assert parse("") is None
  assert parse("I am not sure what to do here.") is None
  assert parse("Sam waits 30 minutes at 2 pm") is None
  assert parse(None) is None


def test_prompt_function_uses_the_shared_reader():
  source = inspect.getsource(rgp.run_gpt_prompt_decide_to_react)
  assert "parse_react_choice(gpt_response) is not None" in source
  assert 'split("Answer: Option")' not in source
