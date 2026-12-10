"""
Author: Joon Sung Park (joonspk@stanford.edu)

File: run_gpt_prompt.py
Description: Defines all run gpt prompt functions. These functions directly
interface with the safe_generate_response function.
"""
import os
import re
import datetime
import sys
import ast

sys.path.append('../../')

from global_methods import *
from persona.prompt_template.gpt_structure import *
from persona.prompt_template.print_prompt import *

TOOL_REGISTRY_AVAILABLE = True
try:
  from tool_registry import get_tool_locations_str, get_tool_for_action_context
except ImportError:
  TOOL_REGISTRY_AVAILABLE = False

# ---------------------------------------------------------------------------
# FIX (poison-wrap bug, Sep 2026): schedule/action text accumulated nested
# paren wraps "(A (B (A (B ...))))" and doubled per replan until movement
# files hit 885MB. All schedule-writing paths scrub through this.
def _clean_action_text(text, max_len=200):
  """Collapse a task string to: plain head + at most ONE paren group,
  hard-capped in length. Safe on already-clean text (idempotent)."""
  if not text:
    return text
  text = str(text).replace("\n", " ").strip()
  head = text.split("(")[0].strip()
  groups = re.findall(r"\(([^()]*)\)", text)
  out = head
  if groups:
    keep = groups[0].strip()
    if keep and keep.lower() != head.lower():
      out = f"{head} ({keep})"
  return out[:max_len].rstrip()

def get_random_alphanumeric(i=6, j=6):
  """
  Returns a random alpha numeric strength that has the length of somewhere
  between i and j.

  INPUT:
    i: min_range for the length
    j: max_range for the length
  OUTPUT:
    an alpha numeric str with the length of somewhere between i and j.
  """
  k = random.randint(i, j)
  x = ''.join(random.choices(string.ascii_letters + string.digits, k=k))
  return x


##############################################################################
# CHAPTER 1: Run GPT Prompt
##############################################################################

def run_gpt_prompt_wake_up_hour(persona, test_input=None, verbose=False):
  """
  Given the persona, returns an integer that indicates the hour when the
  persona wakes up.

  INPUT:
    persona: The Persona class instance
  OUTPUT:
    integer for the wake up hour.
  """
  def create_prompt_input(persona, test_input=None):
    if test_input: return test_input
    prompt_input = [persona.scratch.get_str_iss(),
                    persona.scratch.get_str_lifestyle(),
                    persona.scratch.get_str_firstname()]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    # Was int(resp.split("am")[0]): completion-era models answered "8am";
    # chat models answer "9:00 AM" / "wakes up around **9:00 AM**." — that
    # int() raised on every reply, so ALL agents burned 5 retries and got the
    # fail-safe 8am wake-up (Oct 21 2026, fresh25_1 cold start).
    m = re.search(r'(\d{1,2})(?::\d{2})?\s*([ap])?\.?\s*m?\b',
                  gpt_response.replace("*", ""), re.I)
    cr = int(m.group(1))
    if m.group(2) and m.group(2).lower() == "p" and cr < 12:
      cr += 12
    if not 0 <= cr <= 23:
      raise ValueError(cr)
    return cr

  def __func_validate(gpt_response, prompt=""):
    try: __func_clean_up(gpt_response, prompt="")
    except: return False
    return True

  def get_fail_safe():
    fs = 8
    return fs

  gpt_param = {"engine": "text-davinci-002", "max_tokens": 5,
             "temperature": 0.8, "top_p": 1, "stream": False,
             "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n"]}
  prompt_template = "persona/prompt_template/v2/wake_up_hour_v1.txt"
  prompt_input = create_prompt_input(persona, test_input)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe()

  # Rule fast path (GA_WAKE_RULE, default on): the lifestyle line states the wake hour
  # ("awakes up around 9am"); on 856 recorded calls this regex equals the LLM answer 99.6%
  # (persona-mode agreement is also 99.6%), so the LLM call is skipped. =0 restores the LLM.
  if os.environ.get("GA_WAKE_RULE", "1") != "0":
    _m = re.search(r"(?:awakes?|wakes?)(?: up)?(?: at| around| by)?\s*(?:around\s*)?(\d{1,2})(?::\d\d)?\s*(am|pm)?",
                   " ".join(str(x) for x in prompt_input), re.I)
    if _m:
      _h = int(_m.group(1))
      if (_m.group(2) or "").lower() == "pm" and _h < 12:
        _h += 12
      if 0 <= _h <= 23:
        return _h, [_h, prompt, gpt_param, prompt_input, fail_safe]

  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   model_hint="planning")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]


def clamp_subtask_durations(schedule, parent_dur=None):
  """FIX A (duration sanity): weak-lane LLMs write subtask durations that
  wildly exceed the parent block — 'read a book — 1 hour' decomposing to a
  480-min block froze agents in place for half a sim-day. Cap each subtask at
  120 min; if parent_dur is known, rescale the whole block to match it."""
  if not schedule:
    return schedule
  clamped = []
  for act, dur in schedule:
    try:
      d = int(dur)
    except (TypeError, ValueError):
      d = 5
    clamped.append([act, max(5, min(d, 120))])
  if parent_dur:
    total = sum(d for _, d in clamped)
    if total > 0 and total != parent_dur:
      scale = parent_dur / total
      clamped = [[a, max(5, round(d * scale))] for a, d in clamped]
      diff = int(parent_dur) - sum(d for _, d in clamped)
      if clamped and diff != 0:
        clamped[-1][1] = max(5, clamped[-1][1] + diff)
  return clamped


def chat_replan_fix_enabled():
  """Chat-replan fixes (span-preserving splice, richer replan prompt,
  robust conversation reflection). GA_CHAT_REPLAN_LEGACY=1 restores the old
  behaviour for A/B comparison."""
  return os.environ.get("GA_CHAT_REPLAN_LEGACY", "0") != "1"


def fit_schedule_to_span(schedule, span_min, step=5):
  """Rescale a revised schedule so its durations sum to exactly span_min.

  A chat replan rewrites a multi-hour window of f_daily_schedule. The old
  code rescaled that whole window to the CHAT's duration (clamp_subtask_
  durations(parent_dur=chat_min)), deleting the rest of the window and
  sliding the remainder of the day earlier (median 40 min lost per chat).
  Here the window keeps its length, so everything after it stays put."""
  if not schedule or not span_min or span_min <= 0:
    return schedule
  items = [[a, max(step, int(d))] for a, d in schedule]
  # more items than the window has steps: the per-item floor would overshoot,
  # so drop the shortest (earliest on ties) until they fit
  while len(items) > 1 and len(items) * step > span_min:
    items.pop(min(range(len(items)), key=lambda i: (items[i][1], i)))
  if len(items) == 1 and items[0][1] != span_min:
    return [[items[0][0], int(span_min)]]
  total = sum(d for _, d in items)
  if total == span_min:
    return items
  scale = span_min / total
  items = [[a, max(step, int(round(d * scale / step)) * step)] for a, d in items]
  diff = int(span_min) - sum(d for _, d in items)
  # absorb the rounding residue in the longest items, never below one step
  order = sorted(range(len(items)), key=lambda i: -items[i][1])
  k = 0
  guard = 0
  while diff != 0 and guard < 10000:
    i = order[k % len(order)]
    delta = step if diff > 0 else -step
    if diff > 0 or items[i][1] + delta >= step:
      move = min(abs(diff), step) * (1 if diff > 0 else -1)
      items[i][1] += move
      diff -= move
    k += 1
    guard += 1
  return items


_DECOMP_ITEM_RE = re.compile(r'^\s*(?:\d+\s*[.)]|[-*•])\s+(.*)$')
_DECOMP_TIME_RE = re.compile(
    r'(\d{1,2}):(\d{2})\s*([ap])?\.?\s*m?\.?\s*[–—-]+\s*'
    r'(\d{1,2}):(\d{2})\s*([ap])?\.?\s*m?\.?', re.I)
_DECOMP_MIN_RE = re.compile(r'(\d+)\s*(?:-\s*)?min', re.I)


def _decomp_clock_min(h, m, ap):
  h, m = int(h), int(m)
  if ap:
    ap = ap.lower()
    if ap == 'p' and h != 12:
      h += 12
    elif ap == 'a' and h == 12:
      h = 0
  return h * 60 + m


def parse_loose_task_decomp(text, firstname, total_min):
  """PERF (Oct 21 2026, n68): reasoning cloud models (minimax-m3.1-flash)
  ignore the '1) X is ... (duration in minutes: 5, minutes left: 55)' shape
  and answer with markdown numbered lists ('1. **5:00-5:05 PM:** Eddy
  gathers ...') or tables. The strict parser found zero tasks, so every
  decomposition burned all 5 retries (~40s each, town frozen behind the
  step barrier) and then fell back to the single-task fail-safe anyway.
  Accept numbered/bulleted items and table rows; duration from a time
  range, else an explicit 'N min', else an even share of what's left.
  Returns [[task, minutes], ...] or []."""
  items = []
  for raw in text.split("\n"):
    line = raw.strip()
    if line.startswith("|"):
      cells = [c.strip() for c in line.strip("|").split("|")]
      if len(cells) < 2 or set("".join(cells)) <= set("-: "):
        continue
      if not (_DECOMP_TIME_RE.search(cells[0]) or _DECOMP_MIN_RE.search(" ".join(cells[1:]))):
        continue  # header row
      body = " | ".join(cells)
      task = max(cells, key=len)
    else:
      m = _DECOMP_ITEM_RE.match(line)
      if m:
        body = m.group(1)
      elif _DECOMP_TIME_RE.match(line.replace("**", "")):
        body = line  # bare "12:00 PM–12:05 PM: ..." schedule line
      else:
        continue
      task = body
    plain = body.replace("**", "").replace("__", "")
    dur = None
    t = _DECOMP_TIME_RE.search(plain)
    if t:
      a = _decomp_clock_min(t.group(1), t.group(2), t.group(3) or t.group(6))
      b = _decomp_clock_min(t.group(4), t.group(5), t.group(6) or t.group(3))
      if b > a:
        dur = b - a
    if dur is None:
      mm = _DECOMP_MIN_RE.search(plain)
      if mm:
        dur = int(mm.group(1))
    # task text: drop markdown, the time range, leading separators, the
    # "(duration ...)" tail and the persona's name.
    task = task.replace("**", "").replace("__", "")
    task = _DECOMP_TIME_RE.sub("", task)
    task = re.sub(r'\(.*?min.*?\)', '', task)
    task = re.sub(r'^[\s:—–\-|]+', '', task).strip()
    task = " ".join(task.split())  # minimax emits NBSP / narrow NBSP
    for lead in (f"{firstname} is ", f"{firstname} ", "He is ", "She is ",
                 "They are ", "He ", "She ", "They "):
      if task.startswith(lead):
        task = task[len(lead):]
        break
    task = task.rstrip(" .")
    if task:
      items.append([task, dur])
  if not items:
    return []
  known = sum(d for _, d in items if d)
  unknown = [i for i in items if not i[1]]
  if unknown:
    share = max(5, (max(total_min - known, 0) // len(unknown)) // 5 * 5)
    for i in unknown:
      i[1] = share
  return [[_clean_action_text(t), int(d)] for t, d in items]


_SCHED_RANGE_RE = re.compile(
    r'(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?\s*(?:~|–|—|-|to)\s*'
    r'(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?\s*(?:--|—|–|-|:)?\s*(.*)$', re.I)
_SCHED_CONT_RE = re.compile(
    r'^(\d{1,2}):(\d{2})\s*([ap]\.?m\.?)?\s*(?:--|—|–)\s*(.+)$', re.I)
_SCHED_DUR_RE = re.compile(
    r'\s*\(\s*duration(?: in minutes)?\s*:\s*(\d+)\s*(?:,\s*minutes left\s*:\s*(\d+))?\s*\)', re.I)
_SCHED_WINDOW_RE = re.compile(
    r'schedule from (\d{1,2}):(\d{2})\s*(?:[AP]M)? to (\d{1,2}):(\d{2})\s*(?:[AP]M)?')


def _sched_min(h, m, ap=None):
  h, m = int(h), int(m)
  if ap and ap[0].lower() == 'p' and h < 12:
    h += 12
  elif ap and ap[0].lower() == 'a' and h == 12:
    h = 0
  return h * 60 + m


def _sched_lines(text):
  for raw in text.split("\n"):
    line = raw.replace("**", "").replace("`", "").strip()
    line = re.sub(r'^(?:\d+\s*[.)]|[-*•])\s+', '', line)
    if line:
      yield line


def parse_revised_schedule(prompt, response):
  """PERF (Oct 21 2026, n68): new_decomp_schedule (re-plan after a chat)
  expects the model to CONTINUE the prompt's dangling 'HH:MM ~' line in the
  exact 'HH:MM ~ HH:MM -- act' shape. minimax restarts the whole schedule
  with prose preambles, code fences, '11:00–11:10 — Act' ranges, blank
  lines and a cut-off last line — the strict parser crashed on every one,
  5 retries x ~60s per chat with the town frozen. Parse tolerantly, keep the
  prompt's fixed prefix, then make the result contiguous over the revision
  window so durations sum exactly. Returns [[act, min], ...] or []."""
  win = _SCHED_WINDOW_RE.search(prompt)
  if not win:
    return []
  w0 = _sched_min(win.group(1), win.group(2))
  w1 = _sched_min(win.group(3), win.group(4))
  if w1 <= w0:
    return []
  prefix_text = prompt.split("The revised schedule:")[-1]
  entries = []           # (start, end, act)
  dangling = None
  for line in _sched_lines(prefix_text):
    m = _SCHED_RANGE_RE.match(line)
    if m and m.group(7).strip():
      entries.append((_sched_min(m.group(1), m.group(2), m.group(3)),
                      _sched_min(m.group(4), m.group(5), m.group(6)),
                      m.group(7).strip()))
    else:
      d = re.match(r'^(\d{1,2}):(\d{2})\s*~\s*$', line)
      if d:
        dangling = _sched_min(d.group(1), d.group(2))
  cut = dangling if dangling is not None else (entries[-1][1] if entries else w0)
  first = True
  # Qwen4 (n82 replay) follows the generic free-form system prompt's
  # "task (duration in minutes: X, minutes left: Y)" shape: the suffix leaked
  # into activity names, and a restated schedule with NO clock times parsed to
  # nothing, so the chat line was stretched over the whole window (115/168 min).
  # Lines without times are placed by their "minutes left" (end = w1 - left).
  for line in _sched_lines(response):
    m = _SCHED_RANGE_RE.match(line)
    c = None if m else _SCHED_CONT_RE.match(line)
    if m and m.group(7).strip():
      a = _sched_min(m.group(1), m.group(2), m.group(3))
      b = _sched_min(m.group(4), m.group(5), m.group(6) or m.group(3))
      act = _SCHED_DUR_RE.sub('', m.group(7)).strip()
      if a >= cut and act:
        entries.append((a, b, act))
    elif c and first and dangling is not None:
      entries.append((dangling, _sched_min(c.group(1), c.group(2), c.group(3)),
                      _SCHED_DUR_RE.sub('', c.group(4)).strip()))
    elif not m and not c:
      d = _SCHED_DUR_RE.search(line)
      if d and d.group(2) is not None:
        b = w1 - int(d.group(2))
        a = b - int(d.group(1))
        act = _SCHED_DUR_RE.sub('', line).strip()
        if a >= cut and act:
          entries.append((a, b, act))
    if m or _SCHED_CONT_RE.match(line):
      first = False
  entries.sort(key=lambda e: e[0])
  out = []
  t = w0
  for a, b, act in entries:
    b = min(b, w1)
    if b <= t:
      continue
    if a > t and out:
      out[-1][1] += a - t   # absorb gaps into the previous activity
      t = a
    # (a leading gap before the first entry: it simply starts at w0;
    #  an overlap is clipped: the entry starts where the last one ended)
    out.append([_clean_action_text(act), b - t])
    t = b
    if t >= w1:
      break
  if not out:
    return []
  if t < w1:
    out[-1][1] += w1 - t
  return out


def _ci_match(name, options):
  """Case/punctuation-insensitive pick of `name` from `options` (or None)."""
  if not name:
    return None
  n = name.strip().strip("{}[]()\"'`*.").strip().lower()
  for o in options:
    if o.lower() == n:
      return o
  return None


def run_gpt_prompt_action_location(action_description, persona, maze):
  """PERF (Oct 21 2026): ONE cloud call picks sector, arena and game object
  together — the legacy chain (action_sector -> action_arena ->
  action_game_object) was 3 serial calls on the step's critical path for
  every activity change. The persona's whole accessible spatial tree goes in
  the prompt; the answer is one YAML line "output: <area> | <room> |
  <object>". Returns (sector, arena, game_object); any level that fails
  validation comes back None so the caller can fill it with the legacy
  per-level call. game_object is "<random>" when the arena has no objects."""
  act_world = maze.access_tile(persona.scratch.curr_tile)["world"]
  tree = persona.s_mem.tree.get(act_world, {})
  sectors = []
  for sec in tree:
    # MAR 11 TEMP (verbatim rule from the legacy sector prompt): other
    # families' houses are off-limits.
    if "'s house" in sec and persona.scratch.last_name not in sec:
      continue
    sectors.append(sec)
  if not sectors:
    return None, None, None

  lines = []
  for sec in sectors:
    parts = []
    for arena, objs in (tree.get(sec) or {}).items():
      objs = [o for o in (objs or []) if o]
      parts.append(f"{arena} [{', '.join(objs)}]" if objs else arena)
    lines.append(f"- {sec}: " + "; ".join(parts))
  curr = maze.access_tile(persona.scratch.curr_tile)
  name = persona.scratch.get_str_name()
  act_1 = action_description.split("(")[0].strip()
  act_2 = (action_description.split("(")[-1].rstrip(")").strip()
           if "(" in action_description else "")
  tool_hint = ""
  if TOOL_REGISTRY_AVAILABLE:
    try:
      tool_info = get_tool_for_action_context(action_description)
      if tool_info:
        tool_hint = (f"\nTool hint: consider a '{tool_info['tile_keyword']}' "
                     f"({tool_info['tool_description']}).")
    except Exception:
      pass
  plan_req = persona.scratch.get_str_daily_plan_req()
  prompt = (
    f"{name} lives in {persona.scratch.living_area.split(':')[1]}.\n"
    f"{name} is currently in {curr['sector']}"
    + (f" ({curr['arena']})" if curr.get('arena') else "") + ".\n"
    + (f"{plan_req}\n" if plan_req else "")
    + f"Activity: {act_1}" + (f" ({act_2})" if act_2 and act_2 != act_1 else "")
    + tool_hint + "\n\n"
    f"Places {name} can go — area: room [objects]; room [objects]:\n"
    + "\n".join(lines) + "\n\n"
    "* Stay in the current area if the activity can be done there. Only go "
    "out if the activity needs to take place in another place.\n"
    "* NEVER go into other people's rooms unless necessary.\n"
    "* Pick the area, ONE room of that area, and ONE object of that room, "
    "each copied verbatim from the list.\n"
    "Answer in this exact YAML format:\n"
    "output: <area> | <room> | <object>"
  )

  def _split(resp):
    parts = [x.strip() for x in str(resp).split("|")]
    return parts if len(parts) >= 2 else None

  def __func_validate(gpt_response, prompt=""):
    parts = _split(gpt_response)
    return bool(parts) and _ci_match(parts[0], sectors) is not None

  def __func_clean_up(gpt_response, prompt=""):
    parts = _split(gpt_response)
    sec = _ci_match(parts[0], sectors)
    arenas = list((tree.get(sec) or {}).keys())
    arena = _ci_match(parts[1], arenas) if len(parts) > 1 else None
    obj = None
    if arena is not None:
      objs = [o for o in (tree[sec].get(arena) or []) if o]
      if not objs:
        obj = "<random>"
      elif len(parts) > 2:
        obj = _ci_match(parts[2], objs)
    return (sec, arena, obj)

  gpt_param = {"engine": "text-davinci-002", "max_tokens": 60,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  _lmode = os.environ.get("GA_LOC_LAYA", "off")
  if _lmode == "live":
    try:
      from persona.prompt_template.laya_loc import decide as _loc_decide
      _r = _loc_decide(prompt, name)
      if _r and _r["sector"] in sectors:
        _ar = _r["arena"] if _r["arena"] in (tree.get(_r["sector"]) or {}) else None
        if _ar is not None:
          _objs = [o for o in (tree[_r["sector"]].get(_ar) or []) if o]
          return (_r["sector"], _ar, _r["obj"] if _objs else "<random>")
    except Exception:
      pass
  out = safe_generate_response(prompt, gpt_param, 3, (None, None, None),
                               __func_validate, __func_clean_up)
  out = out if isinstance(out, tuple) else (None, None, None)
  if _lmode == "shadow" and out[0]:
    try:
      from persona.prompt_template.laya_loc import shadow as _loc_shadow
      _loc_shadow(prompt, name, out)
    except Exception:
      pass
  return out


def run_gpt_prompt_daily_plan(persona,
                              wake_up_hour,
                              test_input=None,
                              verbose=False,
                              resource_manager=None):
  """
  Basically the long term planning that spans a day. Returns a list of actions
  that the persona will take today. Usually comes in the following form:
  'wake up and complete the morning routine at 6:00 am',
  'eat breakfast at 7:00 am',..
  Note that the actions come without a period.

  INPUT:
    persona: The Persona class instance
    wake_up_hour: Integer hour when persona wakes up
    test_input: Optional test input for debugging
    verbose: Whether to print debug info
    resource_manager: Optional WorldResourceManager for resource context (Phase 2)
  OUTPUT:
    a list of daily actions in broad strokes.
  """
  def create_prompt_input(persona, wake_up_hour, test_input=None, resource_manager=None):
    if test_input: return test_input
    prompt_input = []
    # Get the identity stable set and append needs summary if available
    iss = persona.scratch.get_str_iss()
    if hasattr(persona.scratch, 'get_str_needs_summary'):
      needs_summary = persona.scratch.get_str_needs_summary()
      iss += f"\nCurrent physical/emotional state: {needs_summary}"

    # Append financial context if available (Phase 5)
    if hasattr(persona.scratch, 'get_str_financial_summary'):
      financial_summary = persona.scratch.get_str_financial_summary()
      if financial_summary:
        iss += f"\n{financial_summary}"

    # Outcome memory (GA_LESSONS): recent failures the planner should account for
    try:
      from persona.cognitive_modules import lessons as _lessons
      if _lessons.enabled():
        _ltxt = _lessons.render(persona.scratch, persona.scratch.curr_time)
        if _ltxt:
          iss += f"\n{_ltxt}"
    except Exception:
      pass

    # Smallville primer: money, the community fund, civic work
    try:
      from economy import town_brief
      from persona.cognitive_modules import plan as _plan_mod
      _tb = town_brief(_plan_mod._ECON_REF.get("e"), persona.name)
      if _tb:
        iss += f"\n{_tb}"
    except Exception:
      pass

    # Append resource context if resource_manager is available (Phase 2)
    if resource_manager is not None:
      try:
        # Use persona's home location for resource context during daily planning
        # Try to find the persona's home address
        persona_name = persona.name
        home_location = f"{persona_name}'s apartment:kitchen" if "apartment" in persona_name.lower() or True else ""
        # Also check current location if available
        curr_location = getattr(persona.scratch, 'act_address', '') or home_location

        resource_context = resource_manager.get_str_resource_context(persona_name, curr_location)
        if resource_context:
          iss += f"\nAvailable resources: {resource_context}"
      except Exception as e:
        # Fail silently - resource context is optional
        pass

    # Append tool locations for tool-aware planning (COO-22)
    if TOOL_REGISTRY_AVAILABLE:
      try:
        tool_locs = get_tool_locations_str(persona.s_mem)
        if tool_locs:
          iss += f"\n\n{tool_locs}"
      except Exception as e:
        pass

    prompt_input += [iss]
    prompt_input += [persona.scratch.get_str_lifestyle()]
    prompt_input += [persona.scratch.get_str_curr_date_str()]
    prompt_input += [persona.scratch.get_str_firstname()]
    prompt_input += [f"{str(wake_up_hour)}:00 am"]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    import re
    cr = []
    # Try newline-separated numbered list first (e.g., "1) wake up at 6:00 am\n2) ...")
    lines = [l.strip() for l in gpt_response.strip().split("\n") if l.strip()]
    for line in lines:
      # Strip leading number + ) or . (e.g., "2) eat breakfast" or "2. eat breakfast")
      m = re.match(r'^\d+\s*[).]\s*', line)
      if m:
        item = line[m.end():].strip()
        if item:
          # Strip LLM artifacts: (minutes left: X), (duration in minutes|duration), etc.
          item = re.sub(r'\s*\((?:minutes left|duration in minutes|duration)[^)]*\)', '', item).strip()
          # FIX (poison-wrap residue): strip nested paren echoes at the daily-plan
          # layer too — this is where 'take a nap (take a nap (take a nap))'
          # entered the schedule. _clean_action_text collapses to head + 1 paren.
          item = _clean_action_text(item)
          # Strip trailing period/comma
          item = item.rstrip('.,').strip()
          cr += [item]
    # Fallback: try original inline format "...am, 2) ...am, 3)"
    if not cr:
      _cr = gpt_response.split(")")
      for i in _cr:
        if not i.strip():
          continue
        if i[-1].isdigit():
          i = i[:-1].strip()
          if i and (i[-1] == "." or i[-1] == ","):
            cr += [i[:-1].strip()]
    return cr

  def __func_validate(gpt_response, prompt=""):
    try:
      result = __func_clean_up(gpt_response, prompt="")
      return len(result) >= 2  # need at least 2 plan items
    except:
      return False

  def get_fail_safe():
    fs = ['wake up and complete the morning routine at 6:00 am',
          'eat breakfast at 7:00 am',
          'read a book from 8:00 am to 12:00 pm',
          'have lunch at 12:00 pm',
          'take a nap from 1:00 pm to 4:00 pm',
          'relax and watch TV from 7:00 pm to 8:00 pm',
          'go to bed at 11:00 pm']
    return fs



  gpt_param = {"engine": "text-davinci-003", "max_tokens": 500,
               "temperature": 1, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/daily_planning_v6.txt"
  prompt_input = create_prompt_input(persona, wake_up_hour, test_input, resource_manager)
  prompt = generate_prompt(prompt_input, prompt_template)
  # FIX (fail-safe epidemic, Sep 2026): the template is a 2023 completion
  # stem ending "1) wake up ... at 8:00 am, 2) ". Chat-native lane models
  # don't continue it — they narrate prose (needs/wallet context makes them
  # write about bladders), all 5 attempts fail the numbered-list validator,
  # and 20/26 agents got the identical canned fail_safe day -> hours of
  # filler ("browsing on their phone"). Tell the model the format outright.
  prompt += ("\n\n---\nOUTPUT FORMAT: continue the plan above as a numbered "
             "list. Output ONLY the list items, one per line, starting at 2), "
             "each like '2) eat breakfast at 7:00 am' or "
             "'3) <their main activity> from 9:00 am to 12:00 pm'. Write 6 to 10 "
             "items covering the whole day until bedtime, fitting this "
             "person's job and interests. No sentences, no commentary, no "
             "feelings - only the list.")
  fail_safe = get_fail_safe()
  # FIX: free_form=True — daily plan needs multi-line numbered list output,
  # not a single {"output": "..."} JSON string which truncates the plan.
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   free_form=True,
                                   model_hint="planning")
  output = ([f"wake up and complete the morning routine at {wake_up_hour}:00 am"]
              + output)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]


def run_gpt_prompt_generate_hourly_schedule(persona,
                                            curr_hour_str,
                                            p_f_ds_hourly_org,
                                            hour_str,
                                            intermission2=None,
                                            test_input=None,
                                            verbose=False):
  def create_prompt_input(persona,
                          curr_hour_str,
                          p_f_ds_hourly_org,
                          hour_str,
                          intermission2=None,
                          test_input=None):
    if test_input: return test_input
    schedule_format = ""
    for i in hour_str:
      schedule_format += f"[{persona.scratch.get_str_curr_date_str()} -- {i}]"
      schedule_format += f" Activity: [Fill in]\n"
    schedule_format = schedule_format[:-1]

    intermission_str = f"Here the originally intended hourly breakdown of"
    intermission_str += f" {persona.scratch.get_str_firstname()}'s schedule today: "
    for count, i in enumerate(persona.scratch.daily_req):
      intermission_str += f"{str(count+1)}) {i}, "
    intermission_str = intermission_str[:-2]

    prior_schedule = ""
    if p_f_ds_hourly_org:
      prior_schedule = "\n"
      for count, i in enumerate(p_f_ds_hourly_org):
        prior_schedule += f"[(ID:{get_random_alphanumeric()})"
        prior_schedule += f" {persona.scratch.get_str_curr_date_str()} --"
        prior_schedule += f" {hour_str[count]}] Activity:"
        prior_schedule += f" {persona.scratch.get_str_firstname()}"
        prior_schedule += f" is {i}\n"

    prompt_ending = f"[(ID:{get_random_alphanumeric()})"
    prompt_ending += f" {persona.scratch.get_str_curr_date_str()}"
    prompt_ending += f" -- {curr_hour_str}] Activity:"
    prompt_ending += f" {persona.scratch.get_str_firstname()} is"

    if intermission2:
      intermission2 = f"\n{intermission2}"

    prompt_input = []
    prompt_input += [schedule_format]
    prompt_input += [persona.scratch.get_str_iss()]

    prompt_input += [prior_schedule + "\n"]
    prompt_input += [intermission_str]
    if intermission2:
      prompt_input += [intermission2]
    else:
      prompt_input += [""]
    prompt_input += [prompt_ending]

    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    import re as _re
    cr = gpt_response.strip().strip('"').strip()

    # The model echoes the prompt structure and may produce things like:
    # "Activity: Isabella is Activity: Isabella completes morning routine (asleep)"
    # "writing research papers. [Monday February 13 -- 09:00 AM] Activity: ..."
    # "Activity: Isabella opens Hobbs Cafe. [Monday February 13 -- 09:00 AM] ..."
    # Goal: extract ONLY the short activity phrase for the current hour.

    # Step 1: Find the FIRST "Activity: [Name] is " and take everything after it.
    # The model echoes the prompt ending ("Activity: Isabella is") before its answer.
    # Taking after the FIRST occurrence strips the echo; subsequent schedule markers
    # are then trimmed in step 3. Using FIRST (not last) handles the case where the
    # model also appends "Activity: Isabella is" at the very end with nothing after it.
    is_matches = list(_re.finditer(
      r'Activity:\s+[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\s+is\s+', cr
    ))
    if is_matches:
      cr = cr[is_matches[0].end():].strip()

    # Step 2: Strip any remaining "Activity: [Name] " prefix (without "is").
    # Run up to 3 passes to handle stacked echoes.
    for _ in range(3):
      new_cr = _re.sub(r'^Activity:\s+(?:[A-Z][a-zA-Z]*\s+)+', '', cr).strip()
      if new_cr == cr:
        break
      cr = new_cr

    # Step 3: Cut at first schedule hour boundary - handles ". [Monday", " [Monday",
    # "] [Monday", and "[ID:xxx" (model sometimes omits the "(" from "[(ID:xxx)").
    cr = _re.split(
      r'[\.\s\]]+\[(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|\(?ID:)',
      cr
    )[0].strip()

    # Step 4: Strip trailing parenthetical object state e.g. "(asleep)", "(idle)"
    cr = _re.sub(r'\s*\([^)]*\)\s*$', '', cr).strip()

    # Step 5: Strip any stray leading bracket markers e.g. [(ID:xxx) ...] or [activity]
    # Also strips lone opening "[" without a closing "]" (split may leave partial bracket).
    cr = _re.sub(r'^\s*\[.*?\]\s*', '', cr).strip()  # full [bracket] form
    cr = _re.sub(r'^\s*\[', '', cr).strip()           # lone [ without closing ]

    # Step 5b: Strip any mid-string [ID:xxx] or [(ID:xxx)] artifact the model snuck in.
    cr = _re.sub(r'\s*\[?\(?\bID:[A-Za-z0-9]+\)?\]?', '', cr).strip()

    # Step 6: Strip any stray trailing bracket chars left over e.g. "activity.]"
    cr = cr.rstrip('.]').rstrip('.').strip('"').strip("'").strip()

    return cr if cr else "asleep"

  def __func_validate(gpt_response, prompt=""):
    try:
      result = __func_clean_up(gpt_response, prompt="")
      return bool(result and result.strip())
    except: return False

  def get_fail_safe():
    fs = "asleep"
    return fs

  # # ChatGPT Plugin ===========================================================
  # def __chat_func_clean_up(gpt_response, prompt=""): ############
  #   cr = gpt_response.strip()
  #   if cr[-1] == ".":
  #     cr = cr[:-1]
  #   return cr

  # def __chat_func_validate(gpt_response, prompt=""): ############
  #   try: __func_clean_up(gpt_response, prompt="")
  #   except: return False
  #   return True

  # print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 10") ########
  # gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v3_ChatGPT/generate_hourly_schedule_v2.txt" ########
  # prompt_input = create_prompt_input(persona,
  #                                    curr_hour_str,
  #                                    p_f_ds_hourly_org,
  #                                    hour_str,
  #                                    intermission2,
  #                                    test_input)  ########
  # prompt = generate_prompt(prompt_input, prompt_template)
  # example_output = "studying for her music classes" ########
  # special_instruction = "The output should ONLY include the part of the sentence that completes the last line in the schedule above." ########
  # fail_safe = get_fail_safe() ########
  # output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
  #                                         __chat_func_validate, __chat_func_clean_up, True,
  #                                         )
  # if output != False:
  #   return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # # ChatGPT Plugin ===========================================================


  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0.5, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n"]}
  prompt_template = "persona/prompt_template/v2/generate_hourly_schedule_v2.txt"
  prompt_input = create_prompt_input(persona,
                                     curr_hour_str,
                                     p_f_ds_hourly_org,
                                     hour_str,
                                     intermission2,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe()

  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                            model_hint="planning")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]








def fit_decomp_to_duration(output, duration, task):
  """Trim a decomposition [[subtask, minutes], ...] to <duration> minutes: keep
  the steps that fit and give the remainder to the last one.

  The list is never empty. A first step longer than the whole block (one
  85-minute step for an 84-minute block: n76, Giorgio Rossi, IndexError on 66
  consecutive ticks) is kept and clipped; with no usable step at all the task
  itself fills the block."""
  fin_output = []
  time_sum = 0
  for item in output or []:
    try:
      if not isinstance(item, (list, tuple)) or len(item) != 2:
        continue
      i_task, i_duration = item
      i_duration = int(i_duration)
    except (ValueError, TypeError):
      continue
    if i_duration <= 0:
      continue
    time_sum += i_duration
    if time_sum <= duration:
      fin_output += [[i_task, i_duration]]
    else:
      if not fin_output:
        fin_output = [[i_task, duration]]
      break
  if not fin_output:
    return [[task, duration]]
  fin_output[-1][1] += duration - sum(d for _, d in fin_output)
  return fin_output


def task_decomp_v5_enabled():
  """Short step lines for the task-breakdown prompt: 'step (N min)'. GA_TASK_DECOMP_V5=0
  restores the v4 prompt and its 'N) Name is ... (duration in minutes: N, minutes
  left: N)' answer shape."""
  return os.environ.get("GA_TASK_DECOMP_V5", "1") != "0"


def sched_rewrite_v3_enabled():
  """Schedule revision answers name only what changes ('new lines, then from step N')
  instead of reprinting the whole remaining schedule. GA_SCHED_REWRITE_V3=0 restores
  the full rewrite."""
  return os.environ.get("GA_SCHED_REWRITE_V3", "1") != "0"


def _decomp_total_minutes(prompt, fallback=None):
  """Minutes the breakdown must fill: the last 'total duration in minutes N' in the
  prompt, else the caller's duration."""
  found = re.findall(r"total duration in minutes\s*:?\s*(\d+)", prompt or "")
  if found:
    return int(found[-1])
  try:
    return int(fallback)
  except (TypeError, ValueError):
    return 0


_SHORT_DECOMP_RE = re.compile(
    r'^\s*(.+?)\s*\(\s*(\d+)\s*-?\s*min(?:ute)?s?\s*\)\s*[.]?\s*$', re.I)


def parse_short_task_decomp(text):
  """v5 breakdown answer: one step per line, '<step> (<n> min)'. Returns
  [[step, minutes], ...] when every line fits that shape, else [] (the v4 and
  loose parsers then take over)."""
  out = []
  for line in _sched_lines(text):
    m = _SHORT_DECOMP_RE.match(line)
    if not m:
      return []
    step = _DECOMP_TIME_RE.sub("", m.group(1))
    step = _clean_action_text(re.sub(r'^[\s:—–\-|]+', '', step).strip())
    if not step:
      return []
    out.append([step, int(m.group(2))])
  return out


_REVISED_FIXED_MARK = "Already scheduled (fixed, do not repeat):"
_RESUME_STEP_RE = re.compile(
    r'^\s*(?:then\s+)?(?:continue\s+(?:with\s+)?)?(?:from\s+)?(?:the\s+)?'
    r'(?:original\s+)?(?:plan\s+)?(?:from\s+)?step\s*#?\s*(\d+)\b', re.I)
_ORIG_STEP_RE = re.compile(r'#(\d+)\s+(\d{1,2}):(\d{2})\s*~\s*(\d{1,2}):(\d{2})\s*--\s*(.+)')
_ORIG_COMPACT_RE = re.compile(r'#(\d+)\s+(.+?)\s*\(\s*(\d+)\s*min(?:ute)?s?\s*\)\s*$', re.M)


def parse_revision_resume(prompt, response):
  """v3 schedule revision (re-plan after an interruption). The prompt lists the
  original plan as numbered steps and the part of the day that is already fixed.
  The answer names only what changes: 'HH:MM ~ HH:MM -- activity' lines for new or
  re-timed activities, then one line 'from step N' meaning: continue with original
  step N and every step after it, unchanged; steps before N are dropped to make
  room. The result is contiguous over the revision window, so its durations sum to
  the window exactly. Returns [[act, min], ...] or [] when nothing usable was said."""
  win = _SCHED_WINDOW_RE.search(prompt)
  if not win:
    return []
  w0 = _sched_min(win.group(1), win.group(2))
  w1 = _sched_min(win.group(3), win.group(4))
  if w1 <= w0:
    return []
  original = []
  compact = list(_ORIG_COMPACT_RE.finditer(prompt))
  if compact:
    original = [(int(m.group(1)), 0, max(1, int(m.group(3))), m.group(2).strip()) for m in compact]
  else:
    for m in _ORIG_STEP_RE.finditer(prompt):
      start_min = _sched_min(m.group(2), m.group(3))
      original.append((int(m.group(1)), start_min,
                       max(1, _sched_min(m.group(4), m.group(5)) - start_min), m.group(6).strip()))
  original.sort()
  cut = None
  fixed = []
  for line in _sched_lines(prompt.split(_REVISED_FIXED_MARK)[-1]):
    m = _SCHED_RANGE_RE.match(line)
    if m and m.group(7).strip():
      a, b = _sched_min(m.group(1), m.group(2)), _sched_min(m.group(4), m.group(5))
      cut = b
      fixed.append((a, min(b, w1), m.group(7).strip()))
    else:
      d = re.match(r'^(\d{1,2}):(\d{2})\s*~\s*$', line)
      if d:
        cut = _sched_min(d.group(1), d.group(2))
  if cut is None:
    return []
  cut = min(max(cut, w0), w1)
  resume = None
  new = []
  prev_end = cut
  for line in _sched_lines(response):
    if resume is None:
      r = _RESUME_STEP_RE.match(line)
      if r:
        resume = int(r.group(1))
        continue
    m = _SCHED_RANGE_RE.match(line)
    c = None if m else _SCHED_CONT_RE.match(line)
    if m and m.group(7).strip():
      a, b = _sched_min(m.group(1), m.group(2)), _sched_min(m.group(4), m.group(5))
      act = _SCHED_DUR_RE.sub('', m.group(7)).strip()
    elif c and c.group(4).strip():
      a, b = prev_end, _sched_min(c.group(1), c.group(2))
      act = _SCHED_DUR_RE.sub('', c.group(4)).strip()
    else:
      continue
    if act and a >= cut and b > a:
      new.append((a, b, act))
      prev_end = b
  # The fixed part comes first, then the new lines; both are made contiguous
  # from the window start.
  plan = []
  t = w0
  for a, b, act in sorted(fixed, key=lambda e: e[0]):
    b = min(b, w1)
    if b <= t:
      continue
    plan.append([_clean_action_text(act), b - t])
    t = b
  t = max(t, cut)
  started = False
  for a, b, act in sorted(new, key=lambda e: e[0]):
    b = min(b, w1)
    if b <= t:
      continue
    if a > t and plan and started:
      plan[-1][1] += a - t   # gap between two new activities: the earlier one runs longer
      t = a
    started = True
    plan.append([_clean_action_text(act), b - t])
    t = b
    if t >= w1:
      break
  settled = len(plan)
  if resume is not None:
    kept = [(dur, act) for step_no, _, dur, act in original if step_no >= resume]
    room = w1 - t
    # When the kept steps no longer fit, shorten them evenly (never below 5
    # minutes) so that as few as possible are dropped. Every round must make
    # progress: an odd length such as 8 minutes goes straight to 5, otherwise a
    # step between 5 and 10 would keep the loop running forever.
    for _ in range(600):
      if not kept or sum(d for d, _ in kept) <= room or not any(d > 5 for d, _ in kept):
        break
      kept = [(max(5, d - 5), act) for d, act in kept]
    for dur, act in kept:
      if t >= w1:
        break
      dur = min(dur, w1 - t)
      plan.append([_clean_action_text(act), dur])
      t += dur
  if not new and len(plan) == settled:
    return []   # nothing was said about the open time
  if t < w1:
    plan[-1][1] += w1 - t
  return plan


def run_gpt_prompt_task_decomp(persona,
                               task,
                               duration,
                               test_input=None,
                               verbose=False):
  # FIX (poison-wrap, Oct 21 2026 n68): the INPUT task can already be nested
  # ("tidying up (tidying up) (tidying up (tidying up)) ...") — each re-decomp
  # wrapped it again via f"{task} ({decomp_task})", doubling prompt size.
  task = _clean_action_text(task)

  def create_prompt_input(persona, task, duration, test_input=None):

    """
    Today is Saturday June 25. From 00:00 ~ 06:00am, Maeve is
    planning on sleeping, 06:00 ~ 07:00am, Maeve is
    planning on waking up and doing her morning routine,
    and from 07:00am ~08:00am, Maeve is planning on having breakfast.
    """

    curr_f_org_index = persona.scratch.get_f_daily_schedule_hourly_org_index()
    all_indices = []
    # if curr_f_org_index > 0:
    #   all_indices += [curr_f_org_index-1]
    all_indices += [curr_f_org_index]
    if curr_f_org_index+1 <= len(persona.scratch.f_daily_schedule_hourly_org):
      all_indices += [curr_f_org_index+1]
    if curr_f_org_index+2 <= len(persona.scratch.f_daily_schedule_hourly_org):
      all_indices += [curr_f_org_index+2]

    curr_time_range = ""

    print ("DEBUG")
    print (persona.scratch.f_daily_schedule_hourly_org)
    print (all_indices)

    summ_str = f'Today is {persona.scratch.curr_time.strftime("%B %d, %Y")}. '
    summ_str += f'From '
    for index in all_indices:
      print ("index", index)
      if index < len(persona.scratch.f_daily_schedule_hourly_org):
        start_min = 0
        for i in range(index):
          start_min += persona.scratch.f_daily_schedule_hourly_org[i][1]
        end_min = start_min + persona.scratch.f_daily_schedule_hourly_org[index][1]
        start_time = (datetime.datetime.strptime("00:00:00", "%H:%M:%S")
                      + datetime.timedelta(minutes=start_min))
        end_time = (datetime.datetime.strptime("00:00:00", "%H:%M:%S")
                      + datetime.timedelta(minutes=end_min))
        start_time_str = start_time.strftime("%H:%M")   # was %H:%M%p -> "13:00PM"
        end_time_str = end_time.strftime("%H:%M")
        summ_str += f"{start_time_str} ~ {end_time_str}, {persona.name} is planning on {persona.scratch.f_daily_schedule_hourly_org[index][0]}, "
        if curr_f_org_index+1 == index:
          curr_time_range = f'{start_time_str} ~ {end_time_str}'
    summ_str = summ_str[:-2] + "."

    prompt_input = []
    prompt_input += [persona.scratch.get_str_iss()]
    prompt_input += [summ_str]
    # prompt_input += [persona.scratch.get_str_curr_date_str()]
    prompt_input += [persona.scratch.get_str_firstname()]
    prompt_input += [persona.scratch.get_str_firstname()]
    prompt_input += [task]
    prompt_input += [curr_time_range]
    prompt_input += [duration]
    prompt_input += [persona.scratch.get_str_firstname()]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    print ("TOODOOOOOO")
    print (gpt_response)
    print ("-==- -==- -==- ")

    # TODO SOMETHING HERE sometimes fails... See screenshot
    temp = [i.strip() for i in gpt_response.split("\n")]
    _cr = []
    cr = []
    for count, i in enumerate(temp):
      if count != 0:
        _cr += [" ".join([j.strip () for j in i.split(" ")][3:])]
      else:
        _cr += [i]
    for count, i in enumerate(_cr):
      k = [j.strip() for j in i.split("(duration in minutes:")]
      if len(k) < 2:
        continue  # skip malformed lines missing duration marker
      task = k[0].strip()
      if not task:
        continue  # skip empty tasks
      if task[-1] == ".":
        task = task[:-1]
      # FIX (poison-wrap bug): strip nested paren echoes before they enter
      # the schedule; cap length.
      task = _clean_action_text(task)
      try:
        duration = int(k[1].split(",")[0].strip())
      except (ValueError, IndexError):
        continue  # skip lines with unparseable duration
      cr += [[task, duration]]

    total_expected_min = _decomp_total_minutes(prompt)
    if not cr:
      cr = parse_short_task_decomp(gpt_response)
    if not cr:
      cr = parse_loose_task_decomp(gpt_response,
                                   persona.scratch.get_str_firstname(),
                                   total_expected_min)
      # Loose answers often re-time the block (the model "fixed" a 60-min
      # dinner into its own window): rescale to the requested total.
      cr = clamp_subtask_durations(cr, parent_dur=total_expected_min)

    # FIX A (duration sanity, defense-in-depth): even after the parent-block
    # clamp upstream, cap individual subtasks at 120 min.
    cr = clamp_subtask_durations(cr)

    # TODO -- now, you need to make sure that this is the same as the sum of
    #         the current action sequence.
    curr_min_slot = [["dummy", -1],] # (task_name, task_index)
    for count, i in enumerate(cr):
      i_task = i[0]
      i_duration = i[1]

      i_duration -= (i_duration % 5)
      if i_duration > 0:
        for j in range(i_duration):
          curr_min_slot += [(i_task, count)]
    curr_min_slot = curr_min_slot[1:]

    if len(curr_min_slot) > total_expected_min:
      last_task = curr_min_slot[60]
      for i in range(1, 6):
        curr_min_slot[-1 * i] = last_task
    elif len(curr_min_slot) < total_expected_min:
      last_task = curr_min_slot[-1]
      for i in range(total_expected_min - len(curr_min_slot)):
        curr_min_slot += [last_task]

    cr_ret = [["dummy", -1],]
    for task, task_index in curr_min_slot:
      if task != cr_ret[-1][0]:
        cr_ret += [[task, 1]]
      else:
        cr_ret[-1][1] += 1
    cr = cr_ret[1:]

    return cr

  def __func_validate(gpt_response, prompt=""):
    if not gpt_response or not gpt_response.strip():
      return False
    try: 
      # FIX: must pass prompt so __func_clean_up can parse total_expected_min from it
      result = __func_clean_up(gpt_response, prompt=prompt)
      return bool(result)  # valid only if we got at least one parsed task
    except Exception as e:
      print(f"[task_decomp validate] failed: {e}")
      return False

  def get_fail_safe():
    # FIX: Don't substitute "asleep" - preserve the actual task so decomp failure
    # doesn't silently replace daytime activities with sleeping.
    # The caller (run_gpt_prompt_task_decomp) will extend the last entry to fill
    # the full duration, so returning [[task, duration]] gives us the activity intact.
    fs = [[task, duration]]
    return fs

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 1000,
             "temperature": 0, "top_p": 1, "stream": False,
             "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # v4 (Oct 21 2026): v3's kindergarten-lesson example leaked into 27% of
  # minimax decompositions of unrelated activities; see the v4 header.
  prompt_template = ("persona/prompt_template/v2/task_decomp_v5.txt"
                     if task_decomp_v5_enabled()
                     else "persona/prompt_template/v2/task_decomp_v4.txt")
  prompt_input = create_prompt_input(persona, task, duration)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe()

  print ("?????")
  print (prompt)
  # FIX: free_form=True - task decomp needs multi-line numbered list output,
  # not a single {"output": "..."} JSON string. Schema constraint breaks this.
  _dc_on = os.environ.get("GA_DECOMP_CACHE", "1") == "1"
  output = None
  if _dc_on:
    try:
      from persona.prompt_template import decomp_cache as _dcache
      output = _dcache.lookup(persona, task, duration)
    except Exception:
      output = None
  if not output:
    output = safe_generate_response(prompt, gpt_param, 5, get_fail_safe(),
                                     __func_validate, __func_clean_up,
                                     free_form=True,
                                     model_hint="decomp")
    if _dc_on:
      try:
        _dcache.add(persona, task, duration, output)
      except Exception:
        pass

  # TODO THERE WAS A BUG HERE...
  # This is for preventing overflows...
  """
  File "/Users/joonsungpark/Desktop/Stanford/Projects/
  generative-personas/src_exploration/reverie_simulation/
  brain/get_next_action_v3.py", line 364, in run_gpt_prompt_task_decomp
  fin_output[-1][1] += (duration - ftime_sum)
  IndexError: list index out of range
  """

  print ("IMPORTANT VVV DEBUG")

  # print (prompt_input)
  # print (prompt)
  print (output)

  fin_output = fit_decomp_to_duration(output, duration, task)
  output = fin_output



  task_decomp = output
  ret = []
  for decomp_task, duration in task_decomp:
    ret += [[f"{task} ({decomp_task})", duration]]
  output = ret


  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_action_sector(action_description,
                                persona,
                                maze,
                                test_input=None,
                                verbose=False):
  # --- JEV fast path: letter-scored choice over accessible sectors ------
  try:
    from persona.prompt_template.jev_scoring import jev_score_choice, USE_JEV_SCORING
    if USE_JEV_SCORING:
      act_world = f"{maze.access_tile(persona.scratch.curr_tile)['world']}"
      # MAR 11 TEMP filtering (verbatim from legacy path)
      accessible_sector_str = persona.s_mem.get_str_accessible_sectors(act_world)
      curr = accessible_sector_str.split(", ")
      fin_accessible_sectors = []
      for i in curr:
        if "'s house" in i:
          if persona.scratch.last_name in i:
            fin_accessible_sectors += [i]
        else:
          fin_accessible_sectors += [i]
      if fin_accessible_sectors:
        action_desc_1 = action_description.split("(")[0].strip()
        jev_prompt = (
          f"{persona.scratch.name} lives in {persona.scratch.living_area.split(':')[1]} "
          f"and is currently in {maze.access_tile(persona.scratch.curr_tile)['sector']}. \n"
          f"Activity: {action_desc_1}\n"
          f"Which area should they go to for this activity? Stay in the current area "
          f"if the activity can be done there. Options:\n__JEV_OPTIONS__\n"
          f"Answer with the letter only:"
        )
        jev_out = jev_score_choice(jev_prompt, fin_accessible_sectors, kind="sector")
        if jev_out is not None:
          return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(action_description, persona, maze, test_input=None):
    act_world = f"{maze.access_tile(persona.scratch.curr_tile)['world']}"

    prompt_input = []

    prompt_input += [persona.scratch.get_str_name()]
    prompt_input += [persona.scratch.living_area.split(":")[1]]
    x = f"{act_world}:{persona.scratch.living_area.split(':')[1]}"
    prompt_input += [persona.s_mem.get_str_accessible_sector_arenas(x)]


    prompt_input += [persona.scratch.get_str_name()]
    prompt_input += [f"{maze.access_tile(persona.scratch.curr_tile)['sector']}"]
    x = f"{act_world}:{maze.access_tile(persona.scratch.curr_tile)['sector']}"
    prompt_input += [persona.s_mem.get_str_accessible_sector_arenas(x)]

    if persona.scratch.get_str_daily_plan_req() != "":
      prompt_input += [f"\n{persona.scratch.get_str_daily_plan_req()}"]
    else:
      prompt_input += [""]


    # MAR 11 TEMP
    accessible_sector_str = persona.s_mem.get_str_accessible_sectors(act_world)
    curr = accessible_sector_str.split(", ")
    fin_accessible_sectors = []
    for i in curr:
      if "'s house" in i:
        if persona.scratch.last_name in i:
          fin_accessible_sectors += [i]
      else:
        fin_accessible_sectors += [i]
    accessible_sector_str = ", ".join(fin_accessible_sectors)
    # END MAR 11 TEMP

    prompt_input += [accessible_sector_str]



    action_description_1 = action_description
    action_description_2 = action_description
    if "(" in action_description:
      action_description_1 = action_description.split("(")[0].strip()
      action_description_2 = action_description.split("(")[-1][:-1]
    prompt_input += [persona.scratch.get_str_name()]
    prompt_input += [action_description_1]

    # COO-22: Include tool context for tool-aware planning
    tool_context = ""
    if TOOL_REGISTRY_AVAILABLE:
      tool_info = get_tool_for_action_context(action_description)
      if tool_info:
        tool_context = f"\nTool hint: For '{action_description}', consider finding a '{tool_info['tile_keyword']}' ({tool_info['tool_description']})."
    prompt_input += [action_description_2 + tool_context]
    prompt_input += [persona.scratch.get_str_name()]
    return prompt_input







  def __func_clean_up(gpt_response, prompt=""):
    import re
    # FIX: _ollama_generate already extracts value from {"output": "..."}, so
    # there's no "}" to split on. Just strip the value cleanly.
    cleaned_response = gpt_response.split("}")[0]  # harmless if no }
    cleaned_response = cleaned_response.strip().lstrip("{[(\"'").rstrip("}])\"'").strip()
    # FIX: If model leaked verbose reasoning, extract last colon segment
    if len(cleaned_response) > 50 or ("should go" in cleaned_response.lower() or "following" in cleaned_response.lower()):
      if ":" in cleaned_response:
        cleaned_response = cleaned_response.split(":")[-1].strip().rstrip("}])\"'").strip()
      if len(cleaned_response) > 50:
        cleaned_response = cleaned_response.split()[-1].strip()
    return cleaned_response

  def __func_validate(gpt_response, prompt=""):
    if len(gpt_response.strip()) < 1:
      return False
    # FIX: removed "}" requirement - schema JSON extraction already strips it.
    # Just check it's a non-empty single-token response with no commas.
    if "," in gpt_response:
      return False
    # FIX: Sector names are short — reject verbose reasoning leakage
    if len(gpt_response.strip()) > 80:
      return False
    return True

  def get_fail_safe():
    fs = ("kitchen")
    return fs


  # # ChatGPT Plugin ===========================================================
  # def __chat_func_clean_up(gpt_response, prompt=""): ############
  #   cr = gpt_response.strip()
  #   return cr

  # def __chat_func_validate(gpt_response, prompt=""): ############
  #   try:
  #     gpt_response = __func_clean_up(gpt_response, prompt="")
  #   except:
  #     return False
  #   return True

  # print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 20") ########
  # gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v3_ChatGPT/action_location_sector_v2.txt" ########
  # prompt_input = create_prompt_input(action_description, persona, maze)  ########
  # prompt = generate_prompt(prompt_input, prompt_template)
  # example_output = "Johnson Park" ########
  # special_instruction = "The value for the output must contain one of the area options above verbatim (including lower/upper case)." ########
  # fail_safe = get_fail_safe() ########
  # output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
  #                                         __chat_func_validate, __chat_func_clean_up, False)
  # if output != False:
  #   return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # # ChatGPT Plugin ===========================================================





  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v1/action_location_sector_v1.txt"
  prompt_input = create_prompt_input(action_description, persona, maze)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)
  y = f"{maze.access_tile(persona.scratch.curr_tile)['world']}"
  x = [i.strip() for i in persona.s_mem.get_str_accessible_sectors(y).split(",")]
  if output not in x:
    x_lower = {i.lower(): i for i in x}
    if output.lower() in x_lower:
      output = x_lower[output.lower()]
    elif x:
      output = persona.scratch.living_area.split(":")[1]
    else:
      output = persona.scratch.living_area.split(":")[1]

  print ("DEBUG", random.choice(x), "------", output)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_action_arena(action_description,
                                persona,
                                maze, act_world, act_sector,
                                test_input=None,
                                verbose=False):
  # --- JEV fast path: letter-scored choice over arenas in the sector ----
  try:
    from persona.prompt_template.jev_scoring import jev_score_choice, USE_JEV_SCORING
    if USE_JEV_SCORING:
      x = f"{act_world}:{act_sector}"
      accessible_arena_str = persona.s_mem.get_str_accessible_sector_arenas(x)
      arenas = [a.strip() for a in accessible_arena_str.split(",") if a.strip()]
      if arenas:
        action_desc_1 = action_description.split("(")[0].strip()
        jev_prompt = (
          f"{persona.scratch.name} is going to {act_sector}, which has the following areas: \n"
          f"__JEV_OPTIONS__\n\n"
          f"Activity: {action_desc_1}\n"
          f"Stay in the current area if the activity can be done there. "
          f"NEVER go into other people's rooms unless necessary.\n"
          f"Which area in {act_sector} should {persona.scratch.name} go to for this activity? "
          f"Answer with the letter only:"
        )
        jev_out = jev_score_choice(jev_prompt, arenas, kind="arena")
        if jev_out is not None:
          return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(action_description, persona, maze, act_world, act_sector, test_input=None):
    prompt_input = []
    # prompt_input += [persona.scratch.get_str_name()]
    # prompt_input += [maze.access_tile(persona.scratch.curr_tile)["arena"]]
    # prompt_input += [maze.access_tile(persona.scratch.curr_tile)["sector"]]
    prompt_input += [persona.scratch.get_str_name()]
    x = f"{act_world}:{act_sector}"
    prompt_input += [act_sector]

    # MAR 11 TEMP
    accessible_arena_str = persona.s_mem.get_str_accessible_sector_arenas(x)
    curr = accessible_arena_str.split(", ")
    fin_accessible_arenas = []
    for i in curr:
      if "'s room" in i:
        if persona.scratch.last_name in i:
          fin_accessible_arenas += [i]
      else:
        fin_accessible_arenas += [i]
    accessible_arena_str = ", ".join(fin_accessible_arenas)
    # END MAR 11 TEMP


    prompt_input += [accessible_arena_str]


    action_description_1 = action_description
    action_description_2 = action_description
    if "(" in action_description:
      action_description_1 = action_description.split("(")[0].strip()
      action_description_2 = action_description.split("(")[-1][:-1]
    prompt_input += [persona.scratch.get_str_name()]
    prompt_input += [action_description_1]

    # COO-22: Include tool context for tool-aware planning
    tool_context = ""
    if TOOL_REGISTRY_AVAILABLE:
      tool_info = get_tool_for_action_context(action_description)
      if tool_info:
        tool_context = f"\nTool hint: Consider finding a '{tool_info['tile_keyword']}' ({tool_info['tool_description']})."
    prompt_input += [action_description_2 + tool_context]
    prompt_input += [persona.scratch.get_str_name()]



    prompt_input += [act_sector]

    prompt_input += [accessible_arena_str]
    # prompt_input += [maze.access_tile(persona.scratch.curr_tile)["arena"]]
    # x = f"{maze.access_tile(persona.scratch.curr_tile)['world']}:{maze.access_tile(persona.scratch.curr_tile)['sector']}:{maze.access_tile(persona.scratch.curr_tile)['arena']}"
    # prompt_input += [persona.s_mem.get_str_accessible_arena_game_objects(x)]


    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    import re
    # Strip thinking blocks
    cr = re.sub(r'<think>.*?</think>', '', gpt_response, flags=re.DOTALL).strip()
    # Strip "Answer: " prefix (model often outputs "Answer: {bedroom}")
    cr = re.sub(r'^Answer:\s*', '', cr, flags=re.IGNORECASE).strip()
    # Take content before } if present, otherwise use whole string
    if "}" in cr:
      cr = cr.split("}")[0]
    # Strip stray JSON delimiters and quotes
    cr = cr.strip().lstrip("{[(\"'").rstrip("}])\"'").strip()
    # FIX: If model leaked verbose reasoning (e.g. "X should go to Y: bedroom"),
    # take the last segment after the final colon or "for sleeping:" style phrase.
    if len(cr) > 50 or ("should go" in cr.lower() or "following area" in cr.lower()):
      # Try to extract last colon-separated segment
      if ":" in cr:
        cr = cr.split(":")[-1].strip().rstrip("}])\"'").strip()
      # If still long (e.g. model said a sentence), take last word-group
      if len(cr) > 50:
        # Take content after last preposition phrase like "for sleeping"
        m = re.search(r'(?:for\s+\w+ing\s*[:\-,]?\s*)(.+)$', cr, re.IGNORECASE)
        if m:
          cr = m.group(1).strip().rstrip("}])\"'").strip()
        else:
          # last resort: take final word
          cr = cr.split()[-1].strip()
    return cr

  def __func_validate(gpt_response, prompt=""):
    import re
    cr = re.sub(r'<think>.*?</think>', '', gpt_response, flags=re.DOTALL).strip()
    cr = re.sub(r'^Answer:\s*', '', cr, flags=re.IGNORECASE).strip()
    if "}" in cr:
      cr = cr.split("}")[0]
    cr = cr.strip().lstrip("{[(\"'").rstrip("}])\"'").strip()
    if len(cr) < 1:
      return False
    if "," in cr:
      return False
    # FIX: Arena names are short — reject verbose reasoning leakage
    # (will trigger retry, giving model another chance)
    if len(cr) > 80:
      return False
    return True

  def get_fail_safe():
    fs = ("kitchen")
    return fs

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v1/action_location_object_vMar11.txt"
  prompt_input = create_prompt_input(action_description, persona, maze, act_world, act_sector)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)
  print (output)
  y = f"{act_world}:{act_sector}"
  x = [i.strip() for i in persona.s_mem.get_str_accessible_sector_arenas(y).split(",")]
  if output not in x:
    x_lower = {i.lower(): i for i in x}
    if output.lower() in x_lower:
      output = x_lower[output.lower()]
    elif x:
      output = random.choice(x)
    else:
      output = fail_safe

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_action_game_object(action_description,
                                      persona,
                                      maze,
                                      temp_address,
                                      test_input=None,
                                      verbose=False):
  # --- JEV fast path: letter-scored choice over objects in the arena ---
  try:
    from persona.prompt_template.jev_scoring import jev_score_choice, USE_JEV_SCORING
    if USE_JEV_SCORING and not TOOL_REGISTRY_AVAILABLE:
      objects = [o.strip() for o in persona.s_mem.get_str_accessible_arena_game_objects(temp_address).split(",") if o.strip()]
      if objects:
        action_desc_1 = action_description.split("(")[0].strip()
        jev_prompt = (
          f"{persona.scratch.name} is in {temp_address.split(':')[-1]}. \n"
          f"Objects available in this area:\n__JEV_OPTIONS__\n\n"
          f"Activity: {action_desc_1}\n"
          f"Which object should {persona.scratch.name} use for this activity? "
          f"Answer with the letter only:"
        )
        jev_out = jev_score_choice(jev_prompt, objects, kind="object")
        if jev_out is not None:
          return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(action_description,
                          persona,
                          temp_address,
                          test_input=None):
    prompt_input = []
    if "(" in action_description:
      action_description = action_description.split("(")[-1][:-1]

    prompt_input += [action_description]
    prompt_input += [persona
                     .s_mem.get_str_accessible_arena_game_objects(temp_address)]
    return prompt_input

  def __func_validate(gpt_response, prompt=""):
    if len(gpt_response.strip()) < 1:
      return False
    return True

  def __func_clean_up(gpt_response, prompt=""):
    # Strip stray punctuation/brackets LLMs inject (e.g. "{main room" → "main room")
    cleaned_response = gpt_response.strip().lstrip("{[(").rstrip("}])").strip()
    # Take only the first line/item if model gave multiple
    cleaned_response = cleaned_response.split("\n")[0].strip()
    return cleaned_response

  def get_fail_safe():
    fs = "bed"
    return fs

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v1/action_object_v2.txt"
  prompt_input = create_prompt_input(action_description,
                                     persona,
                                     temp_address,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)

  x = [i.strip() for i in persona.s_mem.get_str_accessible_arena_game_objects(temp_address).split(",")]
  if output not in x:
    x_lower = {i.lower(): i for i in x}
    if output.lower() in x_lower:
      output = x_lower[output.lower()]
    else:
      # Semantic fallback: strip articles/punctuation and try containment
      # both ways before giving up. Replaces the old random.choice dice
      # roll that sent agents to sleep on refrigerators (GA-8874).
      def _norm(s):
        return s.lower().strip().strip(".,;:'\"()").replace("the ", "").strip()
      out_n = _norm(output)
      matched = None
      for obj in x:
        obj_n = _norm(obj)
        if out_n and (out_n in obj_n or obj_n in out_n):
          matched = obj
          break
      if matched:
        output = matched
      elif x:
        # Deterministic: first object in arena order instead of dice roll.
        # Keeps behavior stable and replayable; fail_safe below if empty.
        output = x[0]
        print(f"[GameObjectFallback] '{output}' not among {x}; using arena-first '{output}'")
      else:
        output = fail_safe

  # COO-22: If a tool matches the action, prefer tool game objects
  if TOOL_REGISTRY_AVAILABLE:
    try:
      tool_info = get_tool_for_action_context(action_description)
      if tool_info:
        tile_keyword = tool_info['tile_keyword']
        for obj in x:
          if tile_keyword.lower() in obj.lower():
            output = obj
            print(f"[ToolAwareness] Preferring tool object '{obj}' for action '{action_description}'")
            break
    except Exception as e:
      pass

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]




def run_gpt_prompt_pronunciatio(action_description, persona, verbose=False):
  def create_prompt_input(action_description):
    if "(" in action_description:
      action_description = action_description.split("(")[-1].split(")")[0]
    prompt_input = [action_description]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    cr = gpt_response.strip()
    if len(cr) > 3:
      cr = cr[:3]
    return cr

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt="")
      if len(gpt_response) == 0:
        return False
    except: return False
    return True

  def get_fail_safe():
    fs = "😋"
    return fs


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    cr = gpt_response.strip()
    if len(cr) > 3:
      cr = cr[:3]
    return cr

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt="")
      if len(gpt_response) == 0:
        return False
    except: return False
    return True
    return True

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 4") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/generate_pronunciatio_v1.txt" ########
  prompt_input = create_prompt_input(action_description)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "🛁🧖‍♀️" ########
  special_instruction = "The value for the output must ONLY contain the emojis." ########
  fail_safe = get_fail_safe()
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, False)
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]





  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 15,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n"]}
  # prompt_template = "persona/prompt_template/v2/generate_pronunciatio_v1.txt"
  # prompt_input = create_prompt_input(action_description)

  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]












def run_gpt_prompt_event_triple(action_description, persona, verbose=False):
  def create_prompt_input(action_description, persona):
    if "(" in action_description:
      action_description = action_description.split("(")[-1].split(")")[0]
    prompt_input = [persona.name,
                    action_description,
                    persona.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    cr = gpt_response.strip()
    cr = cr.split(")")[0].lstrip("(")
    parts = [i.strip() for i in cr.split(",")]
    if len(parts) >= 3:
      return [parts[1], ", ".join(parts[2:])]
    elif len(parts) == 2:
      return parts
    return parts

  def __func_validate(gpt_response, prompt=""):
    try:
      gpt_response = __func_clean_up(gpt_response, prompt="")
      if len(gpt_response) != 2:
        return False
      # Content check: reject JSON-fragment garbage (count-only validation
      # stamped '"predicate": "is"' responses as valid triples).
      for part in gpt_response:
        if ":" in part or "{" in part or "}" in part or '"' in part or len(part) > 80:
          return False
      if not all(part and part.isprintable() for part in gpt_response):
        return False
    except: return False
    return True

  def get_fail_safe(persona):
    fs = (persona.name, "is", "idle")
    return fs


  # ChatGPT Plugin ===========================================================
  # def __chat_func_clean_up(gpt_response, prompt=""): ############
  #   cr = gpt_response.strip()
  #   cr = [i.strip() for i in cr.split(")")[0].split(",")]
  #   return cr

  # def __chat_func_validate(gpt_response, prompt=""): ############
  #   try:
  #     gpt_response = __func_clean_up(gpt_response, prompt="")
  #     if len(gpt_response) != 2:
  #       return False
  #   except: return False
  #   return True

  # print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 5") ########
  # gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v3_ChatGPT/generate_event_triple_v1.txt" ########
  # prompt_input = create_prompt_input(action_description, persona)  ########
  # prompt = generate_prompt(prompt_input, prompt_template)
  # example_output = "(Jane Doe, cooking, breakfast)" ########
  # special_instruction = "The value for the output must ONLY contain the triple. If there is an incomplete element, just say 'None' but there needs to be three elements no matter what." ########
  # fail_safe = get_fail_safe(persona) ########
  # output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
  #                                         __chat_func_validate, __chat_func_clean_up, False)
  # if output != False:
  #   return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================




  gpt_param = {"engine": "text-davinci-003", "max_tokens": 30,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n"]}
  prompt_template = "persona/prompt_template/v2/generate_event_triple_v1.txt"
  prompt_input = create_prompt_input(action_description, persona)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe(persona) ########
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)
  output = (persona.name, output[0], output[1])

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]













def run_gpt_prompt_act_obj_desc(act_game_object, act_desp, persona, verbose=False):
  def create_prompt_input(act_game_object, act_desp, persona):
    prompt_input = [act_game_object,
                    persona.name,
                    act_desp,
                    act_game_object,
                    act_game_object]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    cr = gpt_response.strip().lstrip("{[(").rstrip("}])").strip()
    if cr and cr[-1] == ".": cr = cr[:-1]
    return cr

  def __func_validate(gpt_response, prompt=""):
    try:
      gpt_response = __func_clean_up(gpt_response, prompt="")
    except:
      return False
    return True

  def get_fail_safe(act_game_object):
    fs = f"{act_game_object} is idle"
    return fs

  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    cr = gpt_response.strip().lstrip("{[(").rstrip("}])").strip()
    if cr and cr[-1] == ".": cr = cr[:-1]
    return cr

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      gpt_response = __func_clean_up(gpt_response, prompt="")
    except:
      return False
    return True

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 6") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/generate_obj_event_v1.txt" ########
  prompt_input = create_prompt_input(act_game_object, act_desp, persona)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "being fixed" ########
  special_instruction = "The output should ONLY contain the phrase that should go in <fill in>." ########
  fail_safe = get_fail_safe(act_game_object) ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, False)
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]

  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]









def run_gpt_prompt_act_obj_event_triple(act_game_object, act_obj_desc, persona, verbose=False):
  def create_prompt_input(act_game_object, act_obj_desc):
    prompt_input = [act_game_object,
                    act_obj_desc,
                    act_game_object]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    cr = gpt_response.strip()
    cr = cr.split(")")[0].lstrip("(")
    parts = [i.strip() for i in cr.split(",")]
    if len(parts) >= 3:
      return [parts[1], ", ".join(parts[2:])]
    elif len(parts) == 2:
      return parts
    return parts

  def __func_validate(gpt_response, prompt=""):
    try:
      gpt_response = __func_clean_up(gpt_response, prompt="")
      if len(gpt_response) != 2:
        return False
      # Content check: reject JSON-fragment garbage (count-only validation
      # lets '"predicate": "is"'-style responses pass as valid triples).
      for part in gpt_response:
        if ":" in part or "{" in part or "}" in part or '"' in part or len(part) > 80:
          return False
      if not all(part and part.isprintable() for part in gpt_response):
        return False
    except: return False
    return True

  def get_fail_safe(act_game_object):
    fs = (act_game_object, "is", "idle")
    return fs

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 30,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": ["\n"]}
  prompt_template = "persona/prompt_template/v2/generate_event_triple_v1.txt"
  prompt_input = create_prompt_input(act_game_object, act_obj_desc)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe(act_game_object)
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)
  output = (act_game_object, output[0], output[1])

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]





def run_gpt_prompt_new_decomp_schedule(persona,
                                       main_act_dur,
                                       truncated_act_dur,
                                       start_time_hour,
                                       end_time_hour,
                                       inserted_act,
                                       inserted_act_dur,
                                       test_input=None,
                                       verbose=False,
                                       convo_note=None):
  def create_prompt_input(persona,
                           main_act_dur,
                           truncated_act_dur,
                           start_time_hour,
                           end_time_hour,
                           inserted_act,
                           inserted_act_dur,
                           test_input=None):
    persona_name = persona.name
    start_hour_str = start_time_hour.strftime("%H:%M")   # was "13:00 PM"; _SCHED_WINDOW_RE takes both
    end_hour_str = end_time_hour.strftime("%H:%M")

    original_plan = ""
    for_time = start_time_hour
    _v3 = sched_rewrite_v3_enabled()
    for idx, i in enumerate(main_act_dur):
      if _v3:
        # order and length are all the answer needs; times are left out to keep the prompt short
        original_plan += f'#{idx + 1} {i[0]} ({int(i[1])} min)\n'
      else:
        original_plan += f'{for_time.strftime("%H:%M")} ~ {(for_time + datetime.timedelta(minutes=int(i[1]))).strftime("%H:%M")} -- ' + i[0]
        original_plan += "\n"
      for_time += datetime.timedelta(minutes=int(i[1]))

    new_plan_init = ""
    for_time = start_time_hour
    for count, i in enumerate(truncated_act_dur):
      new_plan_init += f'{for_time.strftime("%H:%M")} ~ {(for_time + datetime.timedelta(minutes=int(i[1]))).strftime("%H:%M")} -- ' + i[0]
      new_plan_init += "\n"
      if count < len(truncated_act_dur) - 1:
        for_time += datetime.timedelta(minutes=int(i[1]))

    cut_s = (for_time + datetime.timedelta(minutes=int(i[1]))).strftime("%H:%M")
    if not _v3:
      new_plan_init += cut_s + " ~"

    prompt_input = [persona_name,
                    start_hour_str,
                    end_hour_str,
                    original_plan,
                    persona_name,
                    inserted_act,
                    inserted_act_dur,
                    persona_name,
                    start_hour_str,
                    end_hour_str,
                    end_hour_str,
                    new_plan_init]
    if convo_note and chat_replan_fix_enabled():
      note = " ".join(str(convo_note).split())[:400]
      prompt_input.append(
          f"What was discussed: {note}. If that means {persona_name} "
          f"agreed to be somewhere or do something at a specific time "
          f"inside this window, put it in the revised schedule at that "
          f"time. ")
    else:
      prompt_input.append("")
    if _v3:
      prompt_input.append(cut_s)
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    if sched_rewrite_v3_enabled():
      return parse_revision_resume(prompt, gpt_response)
    loose = parse_revised_schedule(prompt, gpt_response)
    if loose:
      return loose
    new_schedule = prompt + " " + gpt_response.strip()
    new_schedule = new_schedule.split("The revised schedule:")[-1].strip()
    new_schedule = new_schedule.split("\n")

    ret_temp = []
    for i in new_schedule:
      ret_temp += [i.split(" -- ")]

    ret = []
    for time_str, action in ret_temp:
      start_time = time_str.split(" ~ ")[0].strip()
      end_time = time_str.split(" ~ ")[1].strip()
      delta = datetime.datetime.strptime(end_time, "%H:%M") - datetime.datetime.strptime(start_time, "%H:%M")
      delta_min = int(delta.total_seconds()/60)
      if delta_min < 0: delta_min = 0
      # FIX (poison-wrap bug): the LLM echoes schedule lines verbatim when
      # they already contain nested "(...)" wraps. Nested groups also break
      # the " -- " time split downstream. Keep the plain task head plus at
      # most ONE paren group; cap length so echoes can't compound.
      action = _clean_action_text(action)
      ret += [[action, delta_min]]

    return ret

  def __func_validate(gpt_response, prompt=""):
    try:
      gpt_response = __func_clean_up(gpt_response, prompt)
      dur_sum = 0
      for act, dur in gpt_response:
        dur_sum += dur
        if str(type(act)) != "<class 'str'>":
          return False
        if str(type(dur)) != "<class 'int'>":
          return False
      # The window used to be read from the prompt's FIRST line — but
      # generate_prompt now prepends "IMPORTANT: Respond in English only",
      # so strptime always raised and EVERY re-plan burned 5 retries into
      # the fail-safe, whatever the model said (Oct 21 2026, n68).
      win = _SCHED_WINDOW_RE.search(prompt)
      delta_min = (_sched_min(win.group(3), win.group(4))
                   - _sched_min(win.group(1), win.group(2)))

      if int(dur_sum) != int(delta_min):
        return False

    except:
      return False
    return True

  def get_fail_safe(main_act_dur, truncated_act_dur):
    dur_sum = 0
    for act, dur in main_act_dur: dur_sum += dur

    ret = truncated_act_dur[:]
    ret += main_act_dur[len(ret)-1:]

    # If there are access, we need to trim...
    ret_dur_sum = 0
    count = 0
    over = None
    for act, dur in ret:
      ret_dur_sum += dur
      if ret_dur_sum == dur_sum:
        break
      if ret_dur_sum > dur_sum:
        over = ret_dur_sum - dur_sum
        break
      count += 1

    if over:
      ret = ret[:count+1]
      ret[-1][1] -= over

    return ret

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 1000,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = ("persona/prompt_template/v2/new_decomp_schedule_v3.txt"
                     if chat_replan_fix_enabled() and sched_rewrite_v3_enabled()
                     else "persona/prompt_template/v2/new_decomp_schedule_v2.txt"
                     if chat_replan_fix_enabled()
                     else "persona/prompt_template/v2/new_decomp_schedule_v1.txt")
  prompt_input = create_prompt_input(persona,
                                     main_act_dur,
                                     truncated_act_dur,
                                     start_time_hour,
                                     end_time_hour,
                                     inserted_act,
                                     inserted_act_dur,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)
  fail_safe = get_fail_safe(main_act_dur, truncated_act_dur)
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   free_form=True, model_hint="decision")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]






def _jev_decide_to_talk_prompt(persona, target_persona, retrieved):
  """Build a decide_to_talk prompt ending at the decision point and score it.

  Mirrors the context assembly of run_gpt_prompt_decide_to_talk's
  create_prompt_input, but the prompt ends at 'Answer in "yes" or "no":'
  so the next-token distribution IS the decision.
  """
  from persona.prompt_template.jev_scoring import jev_decide

  last_chat = persona.a_mem.get_last_chat(target_persona.name)
  last_chatted_time = ""
  last_chat_about = ""
  if last_chat:
    last_chatted_time = last_chat.created.strftime("%B %d, %Y, %H:%M:%S")
    last_chat_about = last_chat.description

  context = ""
  for c_node in retrieved["events"]:
    curr_desc = c_node.description.split(" ")
    curr_desc[2:3] = ["was"]
    curr_desc = " ".join(curr_desc)
    context +=  f"{curr_desc}. "
  context += "\n"
  for c_node in retrieved["thoughts"]:
    context +=  f"{c_node.description}. "

  curr_time = persona.scratch.curr_time.strftime("%B %d, %Y, %H:%M:%S")
  init_act_desc = persona.scratch.act_description
  if "(" in init_act_desc:
    init_act_desc = init_act_desc.split("(")[-1][:-1]

  if len(persona.scratch.planned_path) == 0 and "waiting" not in init_act_desc:
    init_p_desc = f"{persona.name} is already {init_act_desc}"
  elif "waiting" in init_act_desc:
    init_p_desc = f"{persona.name} is {init_act_desc}"
  else:
    init_p_desc = f"{persona.name} is on the way to {init_act_desc}"

  target_act_desc = target_persona.scratch.act_description
  if "(" in target_act_desc:
    target_act_desc = target_act_desc.split("(")[-1][:-1]
  if len(target_persona.scratch.planned_path) == 0 and "waiting" not in init_act_desc:
    target_p_desc = f"{target_persona.name} is already {target_act_desc}"
  elif "waiting" in init_act_desc:
    target_p_desc = f"{persona.name} is {init_act_desc}"
  else:
    target_p_desc = f"{target_persona.name} is on the way to {target_act_desc}"

  prompt = (
    "Task -- given context, determine whether the subject will initiate "
    "a conversation with another.\n"
    f"Context: {context}\n"
    f"Right now, it is {curr_time}. {persona.name} and {target_persona.name} "
    f"last chatted at {last_chatted_time} about {last_chat_about}.\n\n"
    f"{init_p_desc}.\n"
    f"{target_p_desc}.\n\n"
    f"Question: Would {persona.name} initiate a conversation with "
    f"{target_persona.name}?\n\n"
    "Options:\n"
    "__JEV_OPTIONS__\n\n"
    'Answer in "yes" or "no":\n'
  )
  choices = {"yes": "yes — initiate a conversation",
             "no": "no — continue current activity"}
  return jev_decide(prompt, choices, return_dist=True)


def run_gpt_prompt_decide_to_talk(persona, target_persona, retrieved,test_input=None,
                                       verbose=False):
  # --- Local JEV-style fast path ---------------------------------------
  # Bounded yes/no decision with a known answer set: score the first
  # next-token distribution instead of generating reasoning + answer.
  # Falls back to the legacy CoT path on low margin or any error.
  try:
    from persona.prompt_template.jev_scoring import jev_decide, USE_JEV_SCORING
    if USE_JEV_SCORING:
      jev_result = _jev_decide_to_talk_prompt(persona, target_persona, retrieved)
      decision, dist = jev_result
      if decision is not None:
        return decision, [decision, f"[JEV] dist={dist}", {}, [], "jev"]
  except Exception as _jev_err:
    # Fail-open: any scorer problem falls through to the legacy CoT path.
    # The simulation must never stall or crash on the experimental path.
    print(f"[JEV] fast path error ({_jev_err.__class__.__name__}: {_jev_err}) "
          f"— falling back to legacy generation")

  def create_prompt_input(init_persona, target_persona, retrieved,
                          test_input=None):
    last_chat = init_persona.a_mem.get_last_chat(target_persona.name)
    last_chatted_time = ""
    last_chat_about = ""
    if last_chat:
      last_chatted_time = last_chat.created.strftime("%B %d, %Y, %H:%M:%S")
      last_chat_about = last_chat.description

    context = ""
    for c_node in retrieved["events"]:
      curr_desc = c_node.description.split(" ")
      curr_desc[2:3] = ["was"]
      curr_desc = " ".join(curr_desc)
      context +=  f"{curr_desc}. "
    context += "\n"
    for c_node in retrieved["thoughts"]:
      context +=  f"{c_node.description}. "

    curr_time = init_persona.scratch.curr_time.strftime("%B %d, %Y, %H:%M:%S")
    init_act_desc = init_persona.scratch.act_description
    if "(" in init_act_desc:
      init_act_desc = init_act_desc.split("(")[-1][:-1]

    if len(init_persona.scratch.planned_path) == 0 and "waiting" not in init_act_desc:
      init_p_desc = f"{init_persona.name} is already {init_act_desc}"
    elif "waiting" in init_act_desc:
      init_p_desc = f"{init_persona.name} is {init_act_desc}"
    else:
      init_p_desc = f"{init_persona.name} is on the way to {init_act_desc}"

    target_act_desc = target_persona.scratch.act_description
    if "(" in target_act_desc:
      target_act_desc = target_act_desc.split("(")[-1][:-1]

    if len(target_persona.scratch.planned_path) == 0 and "waiting" not in init_act_desc:
      target_p_desc = f"{target_persona.name} is already {target_act_desc}"
    elif "waiting" in init_act_desc:
      target_p_desc = f"{init_persona.name} is {init_act_desc}"
    else:
      target_p_desc = f"{target_persona.name} is on the way to {target_act_desc}"


    prompt_input = []
    prompt_input += [context]

    prompt_input += [curr_time]

    prompt_input += [init_persona.name]
    prompt_input += [target_persona.name]
    prompt_input += [last_chatted_time]
    prompt_input += [last_chat_about]


    prompt_input += [init_p_desc]
    prompt_input += [target_p_desc]
    prompt_input += [init_persona.name]
    prompt_input += [target_persona.name]
    return prompt_input

  def __func_validate(gpt_response, prompt=""):
    try:
      return __func_clean_up(gpt_response) in ["yes", "no"]
    except:
      return False

  def __func_clean_up(gpt_response, prompt=""):
    # The Ollama JSON-forced response escapes the literal marker (the model
    # writes 'Answer in \\"yes\\" or \\"no\\": [...'), so splitting on the
    # plain marker never matches and the fail-safe always fired. The answer
    # is the last yes/no token in the response.
    import re
    matches = re.findall(r'\b(yes|no)\b', gpt_response.lower())
    if matches:
      return matches[-1]
    return gpt_response.split("Answer in yes or no:")[-1].strip().lower()

  def get_fail_safe():
    fs = "yes"
    return fs



  gpt_param = {"engine": "text-davinci-003", "max_tokens": 20,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/decide_to_talk_v2.txt"
  prompt_input = create_prompt_input(persona, target_persona, retrieved,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]




def parse_react_choice(resp):
  """Option number ("1"/"2"/"3") stated by a decide-to-react answer, else None.

  The few-shot prompt ends its examples with "Answer: Option N"; qwen4-35b-a3b
  often answers with just "Option N" or "N". The strict form keeps precedence
  (text after the last "Answer: Option"), otherwise the last option the answer
  states is used."""
  try:
    tail = str(resp).split("Answer: Option")[-1].strip().lower()
    if tail in ["3", "2", "1"]:
      return tail
    if re.fullmatch(r"option\s*[123][.\s]*", tail) or re.fullmatch(r"[123][.\s]*", tail):
      return re.findall(r"[123]", tail)[0]
    picks = re.findall(r"option\s*([123])(?!\d)", tail)
    return picks[-1] if picks else None
  except Exception:
    return None


def run_gpt_prompt_decide_to_react(persona, target_persona, retrieved,test_input=None,
                                       verbose=False):
  def create_prompt_input(init_persona, target_persona, retrieved,
                          test_input=None):




    context = ""
    for c_node in retrieved["events"]:
      curr_desc = c_node.description.split(" ")
      curr_desc[2:3] = ["was"]
      curr_desc = " ".join(curr_desc)
      context +=  f"{curr_desc}. "
    context += "\n"
    for c_node in retrieved["thoughts"]:
      context +=  f"{c_node.description}. "

    curr_time = init_persona.scratch.curr_time.strftime("%B %d, %Y, %H:%M:%S")
    init_act_desc = init_persona.scratch.act_description
    if "(" in init_act_desc:
      init_act_desc = init_act_desc.split("(")[-1][:-1]
    if len(init_persona.scratch.planned_path) == 0:
      loc = ""
      if ":" in init_persona.scratch.act_address:
        loc = init_persona.scratch.act_address.split(":")[-1] + " in " + init_persona.scratch.act_address.split(":")[-2]
      init_p_desc = f"{init_persona.name} is already {init_act_desc} at {loc}"
    else:
      loc = ""
      if ":" in init_persona.scratch.act_address:
        loc = init_persona.scratch.act_address.split(":")[-1] + " in " + init_persona.scratch.act_address.split(":")[-2]
      init_p_desc = f"{init_persona.name} is on the way to {init_act_desc} at {loc}"

    target_act_desc = target_persona.scratch.act_description
    if "(" in target_act_desc:
      target_act_desc = target_act_desc.split("(")[-1][:-1]
    if len(target_persona.scratch.planned_path) == 0:
      loc = ""
      if ":" in target_persona.scratch.act_address:
        loc = target_persona.scratch.act_address.split(":")[-1] + " in " + target_persona.scratch.act_address.split(":")[-2]
      target_p_desc = f"{target_persona.name} is already {target_act_desc} at {loc}"
    else:
      loc = ""
      if ":" in target_persona.scratch.act_address:
        loc = target_persona.scratch.act_address.split(":")[-1] + " in " + target_persona.scratch.act_address.split(":")[-2]
      target_p_desc = f"{target_persona.name} is on the way to {target_act_desc} at {loc}"

    prompt_input = []
    prompt_input += [context]
    prompt_input += [curr_time]
    prompt_input += [init_p_desc]
    prompt_input += [target_p_desc]

    prompt_input += [init_persona.name]
    prompt_input += [init_act_desc]
    prompt_input += [target_persona.name]
    prompt_input += [target_act_desc]

    prompt_input += [init_act_desc]
    return prompt_input

  def __func_validate(gpt_response, prompt=""):
    try:
      return parse_react_choice(gpt_response) is not None
    except:
      return False

  def __func_clean_up(gpt_response, prompt=""):
    return parse_react_choice(gpt_response) or get_fail_safe()

  def get_fail_safe():
    fs = "3"
    return fs


  gpt_param = {"engine": "text-davinci-003", "max_tokens": 20,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/decide_to_react_v1.txt"
  prompt_input = create_prompt_input(persona, target_persona, retrieved,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]

















def run_gpt_prompt_create_conversation(persona, target_persona, curr_loc,
                                       test_input=None, verbose=False):
  def create_prompt_input(init_persona, target_persona, curr_loc,
                          test_input=None):

    prev_convo_insert = "\n"
    if init_persona.a_mem.seq_chat:
      for i in init_persona.a_mem.seq_chat:
        if i.object == target_persona.scratch.name:
          v1 = int((init_persona.scratch.curr_time - i.created).total_seconds()/60)
          prev_convo_insert += f'{str(v1)} minutes ago, they had the following conversation.\n'
          for row in i.filling:
            prev_convo_insert += f'{row[0]}: "{row[1]}"\n'
          break
    if prev_convo_insert == "\n":
      prev_convo_insert = ""
    if init_persona.a_mem.seq_chat:
      if int((init_persona.scratch.curr_time - init_persona.a_mem.seq_chat[-1].created).total_seconds()/60) > 480:
        prev_convo_insert = ""


    init_persona_thought_nodes = init_persona.a_mem.retrieve_relevant_thoughts(target_persona.scratch.act_event[0],
                                target_persona.scratch.act_event[1],
                                target_persona.scratch.act_event[2])
    init_persona_thought = ""
    for i in init_persona_thought_nodes:
      init_persona_thought += f"-- {i.description}\n"

    target_persona_thought_nodes = target_persona.a_mem.retrieve_relevant_thoughts(init_persona.scratch.act_event[0],
                                init_persona.scratch.act_event[1],
                                init_persona.scratch.act_event[2])
    target_persona_thought = ""
    for i in target_persona_thought_nodes:
      target_persona_thought += f"-- {i.description}\n"

    init_persona_curr_desc = ""
    if init_persona.scratch.planned_path:
      init_persona_curr_desc = f"{init_persona.name} is on the way to {init_persona.scratch.act_description}"
    else:
      init_persona_curr_desc = f"{init_persona.name} is {init_persona.scratch.act_description}"

    target_persona_curr_desc = ""
    if target_persona.scratch.planned_path:
      target_persona_curr_desc = f"{target_persona.name} is on the way to {target_persona.scratch.act_description}"
    else:
      target_persona_curr_desc = f"{target_persona.name} is {target_persona.scratch.act_description}"


    curr_loc = curr_loc["arena"]

    prompt_input = []
    prompt_input += [init_persona.scratch.get_str_iss()]
    prompt_input += [target_persona.scratch.get_str_iss()]

    prompt_input += [init_persona.name]
    prompt_input += [target_persona.name]
    prompt_input += [init_persona_thought]

    prompt_input += [target_persona.name]
    prompt_input += [init_persona.name]
    prompt_input += [target_persona_thought]

    prompt_input += [init_persona.scratch.curr_time.strftime("%B %d, %Y, %H:%M:%S")]

    prompt_input += [init_persona_curr_desc]
    prompt_input += [target_persona_curr_desc]

    prompt_input += [prev_convo_insert]

    prompt_input += [init_persona.name]
    prompt_input += [target_persona.name]

    prompt_input += [curr_loc]
    prompt_input += [init_persona.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    # print ("???")
    # print (gpt_response)


    gpt_response = (prompt + gpt_response).split("What would they talk about now?")[-1].strip()
    content = re.findall('"([^"]*)"', gpt_response)

    speaker_order = []
    for i in gpt_response.split("\n"):
      name = i.split(":")[0].strip()
      if name:
        speaker_order += [name]

    ret = []
    for count, speaker in enumerate(speaker_order):
      ret += [[speaker, content[count]]]

    return ret

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe(init_persona, target_persona):
    convo = [[init_persona.name, "Hi!"],
             [target_persona.name, "Hi!"]]
    return convo


  gpt_param = {"engine": "text-davinci-003", "max_tokens": 1000,
               "temperature": 0.7, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/create_conversation_v2.txt"
  prompt_input = create_prompt_input(persona, target_persona, curr_loc,
                                     test_input)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe(persona, target_persona)
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                    __func_validate, __func_clean_up, cache=False)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]










def run_gpt_prompt_summarize_conversation(persona, conversation, test_input=None, verbose=False):
  def create_prompt_input(conversation, test_input=None):
    convo_str = ""
    for row in conversation:
      convo_str += f'{row[0]}: "{row[1]}"\n'

    prompt_input = [convo_str]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    ret = "conversing about " + gpt_response.strip()
    return ret

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "conversing with a housemate about morning greetings"


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    ret = "conversing about " + gpt_response.strip()
    return ret

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False


  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 11") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/summarize_conversation_v1.txt" ########
  prompt_input = create_prompt_input(conversation, test_input)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "conversing about what to eat for lunch" ########
  special_instruction = "The output must continue the sentence above by filling in the <fill in> tag. Don't start with 'this is a conversation about...' Just finish the sentence but do not miss any important details (including who are chatting)." ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]


  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/summarize_conversation_v1.txt"
  # prompt_input = create_prompt_input(conversation, test_input)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]




def run_gpt_prompt_extract_keywords(persona, description, test_input=None, verbose=False):
  def create_prompt_input(description, test_input=None):
    if "\n" in description:
      description = description.replace("\n", " <LINE_BREAK> ")
    prompt_input = [description]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    print ("???")
    print (gpt_response)
    gpt_response = gpt_response.strip().split("Emotive keywords:")
    factual = [i.strip() for i in gpt_response[0].split(",")]
    emotive = [i.strip() for i in gpt_response[1].split(",")]
    all_keywords = factual + emotive
    ret = []
    for i in all_keywords:
      if i:
        i = i.lower()
        if i and i[-1] == ".":
          i = i[:-1]
        ret += [i]
    print (ret)
    return set(ret)

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return []

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/get_keywords_v1.txt"
  prompt_input = create_prompt_input(description, test_input)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)


  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]









def run_gpt_prompt_keyword_to_thoughts(persona, keyword, concept_summary, test_input=None, verbose=False):
  def create_prompt_input(persona, keyword, concept_summary, test_input=None):
    prompt_input = [keyword, concept_summary, persona.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = gpt_response.strip()
    return gpt_response

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return ""

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 40,
               "temperature": 0.7, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/keyword_to_thoughts_v1.txt"
  prompt_input = create_prompt_input(persona, keyword, concept_summary)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   model_hint="insight")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]









def run_gpt_prompt_convo_to_thoughts(persona,
                                    init_persona_name,
                                    target_persona_name,
                                    convo_str,
                                    fin_target, test_input=None, verbose=False):
  def create_prompt_input(init_persona_name,
                                    target_persona_name,
                                    convo_str,
                                    fin_target, test_input=None):
    prompt_input = [init_persona_name,
                    target_persona_name,
                    convo_str,
                    init_persona_name,
                    fin_target]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = gpt_response.strip()
    return gpt_response

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return ""

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 40,
               "temperature": 0.7, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/convo_to_thoughts_v1.txt"
  prompt_input = create_prompt_input(init_persona_name,
                                    target_persona_name,
                                    convo_str,
                                    fin_target)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   model_hint="insight")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



























def run_gpt_prompt_event_poignancy(persona, event_description, test_input=None, verbose=False):
  # --- JEV fast path: single forward pass, digits 1-10 ------------------
  try:
    from persona.prompt_template.jev_scoring import jev_score_digit, USE_JEV_SCORING
    if USE_JEV_SCORING:
      jev_prompt = (
        f"Here is a brief description of {persona.scratch.name}. \n"
        f"{persona.scratch.get_str_iss()} \n\n"
        f"On the scale of 1 to 10, where 1 is purely mundane (e.g., brushing teeth, making bed) "
        f"and 10 is extremely poignant (e.g., a break up, college acceptance), "
        f"rate the likely poignancy of the following event for {persona.scratch.name}. \n\n"
        f"Event: {event_description}\n"
        f"Rate (return a number between 1 to 10):"
      )
      jev_out = jev_score_digit(jev_prompt)
      if jev_out is not None:
        return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception as _e:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(persona, event_description, test_input=None):
    prompt_input = [persona.scratch.name,
                    persona.scratch.get_str_iss(),
                    persona.scratch.name,
                    event_description]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = int(gpt_response.strip())
    return gpt_response

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return 4



  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    gpt_response = int(gpt_response)
    return gpt_response

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 7") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/poignancy_event_v1.txt" ########
  prompt_input = create_prompt_input(persona, event_description)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "5" ########
  special_instruction = "The output should ONLY contain ONE integer value on the scale of 1 to 10." ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, False)
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]




  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 3,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/poignancy_event_v1.txt"
  # prompt_input = create_prompt_input(persona, event_description)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]


def run_gpt_prompt_thought_poignancy(persona, event_description, test_input=None, verbose=False):
  # --- JEV fast path: single forward pass, digits 1-10 ------------------
  try:
    from persona.prompt_template.jev_scoring import jev_score_digit, USE_JEV_SCORING
    if USE_JEV_SCORING:
      jev_prompt = (
        f"Here is a brief description of {persona.scratch.name}. \n"
        f"{persona.scratch.get_str_iss()} \n\n"
        f"On the scale of 1 to 10, where 1 is purely mundane (e.g., brushing teeth, making bed) "
        f"and 10 is extremely poignant (e.g., a break up, college acceptance), "
        f"rate the likely poignancy of the following thought for {persona.scratch.name}. \n\n"
        f"Thought: {event_description}\n"
        f"Rate (return a number between 1 to 10):"
      )
      jev_out = jev_score_digit(jev_prompt)
      if jev_out is not None:
        return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(persona, event_description, test_input=None):
    prompt_input = [persona.scratch.name,
                    persona.scratch.get_str_iss(),
                    persona.scratch.name,
                    event_description]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = int(gpt_response.strip())
    return gpt_response

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return 4

  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    gpt_response = int(gpt_response)
    return gpt_response

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 8") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/poignancy_thought_v1.txt" ########
  prompt_input = create_prompt_input(persona, event_description)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "5" ########
  special_instruction = "The output should ONLY contain ONE integer value on the scale of 1 to 10." ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, False)
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]



  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 3,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/poignancy_thought_v1.txt"
  # prompt_input = create_prompt_input(persona, event_description)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_chat_poignancy(persona, event_description, test_input=None, verbose=False):
  # --- JEV fast path: single forward pass, digits 1-10 ------------------
  try:
    from persona.prompt_template.jev_scoring import jev_score_digit, USE_JEV_SCORING
    if USE_JEV_SCORING:
      jev_prompt = (
        f"Here is a brief description of {persona.scratch.name}. \n"
        f"{persona.scratch.get_str_iss()} \n\n"
        f"On the scale of 1 to 10, where 1 is purely mundane (e.g., brushing teeth, making bed) "
        f"and 10 is extremely poignant (e.g., a break up, college acceptance), "
        f"rate the likely poignancy of the following conversation for {persona.scratch.name}. \n\n"
        f"Conversation: {event_description}\n"
        f"Rate (return a number between 1 to 10):"
      )
      jev_out = jev_score_digit(jev_prompt)
      if jev_out is not None:
        return jev_out, ["jev", jev_prompt, "jev", ["jev"], "jev"]
  except Exception:
    pass
  # --- end JEV fast path ------------------------------------------------

  def create_prompt_input(persona, event_description, test_input=None):
    prompt_input = [persona.scratch.name,
                    persona.scratch.get_str_iss(),
                    persona.scratch.name,
                    event_description]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = int(gpt_response.strip())
    return gpt_response

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return 4


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    gpt_response = int(gpt_response)
    return gpt_response

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 9") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/poignancy_chat_v1.txt" ########
  prompt_input = create_prompt_input(persona, event_description)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = "5" ########
  special_instruction = "The output should ONLY contain ONE integer value on the scale of 1 to 10." ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]




  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 3,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/poignancy_chat_v1.txt"
  # prompt_input = create_prompt_input(persona, event_description)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]





def run_gpt_prompt_focal_pt(persona, statements, n, test_input=None, verbose=False):
  def create_prompt_input(persona, statements, n, test_input=None):
    prompt_input = [statements, str(n)]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = "1) " + gpt_response.strip()
    ret = []
    for i in gpt_response.split("\n"):
      ret += [i.split(") ")[-1]]
    return ret

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe(n):
    return ["Who am I"] * n


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    # FIX (reflection wedge): weak lane models return [{"question": ...}]
    # or {"focal_points": [...]} — flatten to a clean list of strings.
    ret = ast.literal_eval(gpt_response.strip())
    if isinstance(ret, dict):
      ret = list(ret.values())
      if len(ret) == 1 and isinstance(ret[0], list):
        ret = ret[0]
    if not isinstance(ret, (list, tuple)):
      ret = [ret]
    out = []
    for item in ret:
      if isinstance(item, dict):
        item = " ".join(str(v) for v in item.values())
      item = str(item).strip()
      if item:
        out.append(item)
    return out

  def __chat_func_validate(gpt_response, prompt=""): ############
    # FIX: previously called the non-chat __func_clean_up, which accepts
    # any string — validation was a no-op. Validate the real parser.
    try:
      ret = __chat_func_clean_up(gpt_response, prompt)
      return len(ret) > 0 and all(isinstance(x, str) for x in ret)
    except Exception:
      return False


  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 12") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/generate_focal_pt_v1.txt" ########
  prompt_input = create_prompt_input(persona, statements, n)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = '["What should Jane do for lunch", "Does Jane like strawberry", "Who is Jane"]' ########
  special_instruction = "Output must be a list of str." ########
  fail_safe = get_fail_safe(n) ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, False)
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]






  gpt_param = {"engine": "text-davinci-003", "max_tokens": 150,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/generate_focal_pt_v1.txt"
  prompt_input = create_prompt_input(persona, statements, n)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe(n)
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]





def run_gpt_prompt_insight_and_guidance(persona, statements, n, test_input=None, verbose=False):
  def create_prompt_input(persona, statements, n, test_input=None):
    prompt_input = [statements, str(n)]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    gpt_response = "1. " + gpt_response.strip()
    ret = dict()
    for i in gpt_response.split("\n"):
      row = i.split(". ")[-1]
      thought = row.split("(because of ")[0].strip()
      evi_raw = row.split("(because of ")[1].split(")")[0].strip()
      evi_raw = re.findall(r'\d+', evi_raw)
      evi_raw = [int(i.strip()) for i in evi_raw]
      ret[thought] = evi_raw
    return ret

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe(n):
    return ["I am hungry"] * n




  gpt_param = {"engine": "text-davinci-003", "max_tokens": 150,
               "temperature": 0.5, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/insight_and_evidence_v1.txt"
  prompt_input = create_prompt_input(persona, statements, n)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe(n)
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   model_hint="insight")

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]








def run_gpt_prompt_agent_chat_summarize_ideas(persona, target_persona, statements, curr_context, test_input=None, verbose=False):
  def create_prompt_input(persona, target_persona, statements, curr_context, test_input=None):
    prompt_input = [persona.scratch.get_str_curr_date_str(), curr_context, persona.scratch.currently,
                    statements, persona.scratch.name, target_persona.scratch.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    return gpt_response.split('"')[0].strip()

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 17") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/summarize_chat_ideas_v1.txt" ########
  prompt_input = create_prompt_input(persona, target_persona, statements, curr_context)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = 'Jane Doe is working on a project' ########
  special_instruction = 'The output should be a string that responds to the question.' ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]



  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 150,
  #              "temperature": 0.5, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/summarize_chat_ideas_v1.txt"
  # prompt_input = create_prompt_input(persona, target_persona, statements, curr_context)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]




def run_gpt_prompt_agent_chat_summarize_relationship(persona, target_persona, statements, test_input=None, verbose=False):
  def create_prompt_input(persona, target_persona, statements, test_input=None):
    prompt_input = [statements, persona.scratch.name, target_persona.scratch.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    return gpt_response.split('"')[0].strip()

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 18") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/summarize_chat_relationship_v2.txt" ########
  prompt_input = create_prompt_input(persona, target_persona, statements)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = 'Jane Doe is working on a project' ########
  special_instruction = 'The output should be a string that responds to the question.' ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]


  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 150,
  #              "temperature": 0.5, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/summarize_chat_relationship_v1.txt"
  # prompt_input = create_prompt_input(persona, target_persona, statements)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]





def run_gpt_prompt_agent_chat(maze, persona, target_persona,
                               curr_context,
                               init_summ_idea,
                               target_summ_idea, test_input=None, verbose=False):
  def create_prompt_input(persona, target_persona, curr_context, init_summ_idea, target_summ_idea, test_input=None):
    prev_convo_insert = "\n"
    if persona.a_mem.seq_chat:
      for i in persona.a_mem.seq_chat:
        if i.object == target_persona.scratch.name:
          v1 = int((persona.scratch.curr_time - i.created).total_seconds()/60)
          prev_convo_insert += f'{str(v1)} minutes ago, {persona.scratch.name} and {target_persona.scratch.name} were already {i.description} This context takes place after that conversation.'
          break
    if prev_convo_insert == "\n":
      prev_convo_insert = ""
    if persona.a_mem.seq_chat:
      if int((persona.scratch.curr_time - persona.a_mem.seq_chat[-1].created).total_seconds()/60) > 480:
        prev_convo_insert = ""
    print (prev_convo_insert)

    curr_sector = f"{maze.access_tile(persona.scratch.curr_tile)['sector']}"
    curr_arena= f"{maze.access_tile(persona.scratch.curr_tile)['arena']}"
    curr_location = f"{curr_arena} in {curr_sector}"


    prompt_input = [persona.scratch.currently,
                    target_persona.scratch.currently,
                    prev_convo_insert,
                    curr_context,
                    curr_location,

                    persona.scratch.name,
                    init_summ_idea,
                    persona.scratch.name,
                    target_persona.scratch.name,

                    target_persona.scratch.name,
                    target_summ_idea,
                    target_persona.scratch.name,
                    persona.scratch.name,

                    persona.scratch.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    print (gpt_response)

    gpt_response = (prompt + gpt_response).split("Here is their conversation.")[-1].strip()
    content = re.findall('"([^"]*)"', gpt_response)

    speaker_order = []
    for i in gpt_response.split("\n"):
      name = i.split(":")[0].strip()
      if name:
        speaker_order += [name]

    ret = []
    for count, speaker in enumerate(speaker_order):
      ret += [[speaker, content[count]]]

    return ret



  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."




  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    # ret = ast.literal_eval(gpt_response)

    print ("a;dnfdap98fh4p9enf HEREE!!!")
    for row in gpt_response:
      print (row)

    return gpt_response

  def __chat_func_validate(gpt_response, prompt=""): ############
    return True


  # print ("HERE JULY 23 -- ----- ") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/agent_chat_v1.txt" ########
  prompt_input = create_prompt_input(persona, target_persona, curr_context, init_summ_idea, target_summ_idea)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = '[["Jane Doe", "Hi!"], ["John Doe", "Hello there!"] ... ]' ########
  special_instruction = 'The output should be a list of list where the inner lists are in the form of ["<Name>", "<Utterance>"].' ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  # print ("HERE END JULY 23 -- ----- ") ########
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]






  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 2000,
  #              "temperature": 0.7, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/agent_chat_v1.txt"
  # prompt_input = create_prompt_input(persona, target_persona, curr_context, init_summ_idea, target_summ_idea)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]


# =======================
# =======================
# =======================
# =======================







def run_gpt_prompt_summarize_ideas(persona, statements, question, test_input=None, verbose=False):
  def create_prompt_input(persona, statements, question, test_input=None):
    prompt_input = [statements, persona.scratch.name, question]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    return gpt_response.split('"')[0].strip()

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 16") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/summarize_ideas_v1.txt" ########
  prompt_input = create_prompt_input(persona, statements, question)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = 'Jane Doe is working on a project' ########
  special_instruction = 'The output should be a string that responds to the question.' ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]


  # gpt_param = {"engine": "text-davinci-003", "max_tokens": 150,
  #              "temperature": 0.5, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v2/summarize_ideas_v1.txt"
  # prompt_input = create_prompt_input(persona, statements, question)
  # prompt = generate_prompt(prompt_input, prompt_template)

  # fail_safe = get_fail_safe()
  # output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
  #                                  __func_validate, __func_clean_up)

  # if debug or verbose:
  #   print_run_prompts(prompt_template, persona, gpt_param,
  #                     prompt_input, prompt, output)

  # return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_generate_next_convo_line(persona, interlocutor_desc, prev_convo, retrieved_summary, test_input=None, verbose=False):
  def create_prompt_input(persona, interlocutor_desc, prev_convo, retrieved_summary, test_input=None):
    prompt_input = [persona.scratch.name,
                    persona.scratch.get_str_iss(),
                    persona.scratch.name,
                    interlocutor_desc,
                    prev_convo,
                    persona.scratch.name,
                    retrieved_summary,
                    persona.scratch.name,]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."



  # # ChatGPT Plugin ===========================================================
  # def __chat_func_clean_up(gpt_response, prompt=""): ############
  #   return gpt_response.split('"')[0].strip()

  # def __chat_func_validate(gpt_response, prompt=""): ############
  #   try:
  #     __func_clean_up(gpt_response, prompt)
  #     return True
  #   except:
  #     return False

  # print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 15") ########
  # gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
  #              "temperature": 0, "top_p": 1, "stream": False,
  #              "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  # prompt_template = "persona/prompt_template/v3_ChatGPT/generate_next_convo_line_v1.txt" ########
  # prompt_input = create_prompt_input(persona, interlocutor_desc, prev_convo, retrieved_summary)  ########
  # prompt = generate_prompt(prompt_input, prompt_template)
  # example_output = 'Hello' ########
  # special_instruction = 'The output should be a string that responds to the question. Again, only use the context included in the "Note" to generate the response' ########
  # fail_safe = get_fail_safe() ########
  # output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
  #                                         __chat_func_validate, __chat_func_clean_up, True,
  #                                         )
  # if output != False:
  #   return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # # ChatGPT Plugin ===========================================================



  gpt_param = {"engine": "text-davinci-003", "max_tokens": 250,
               "temperature": 1, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/generate_next_convo_line_v1.txt"
  prompt_input = create_prompt_input(persona, interlocutor_desc, prev_convo, retrieved_summary)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                             model_hint="convo", cache=False)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]






def run_gpt_prompt_generate_whisper_inner_thought(persona, whisper, test_input=None, verbose=False):
  def create_prompt_input(persona, whisper, test_input=None):
    prompt_input = [persona.scratch.name, whisper]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/whisper_inner_thought_v1.txt"
  prompt_input = create_prompt_input(persona, whisper)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up, cache=False)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_planning_thought_on_convo(persona, all_utt, test_input=None, verbose=False):
  def create_prompt_input(persona, all_utt, test_input=None):
    prompt_input = [all_utt, persona.scratch.name, persona.scratch.name, persona.scratch.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/planning_thought_on_convo_v1.txt"
  prompt_input = create_prompt_input(persona, all_utt)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up,
                                   model_hint="insight", cache=False)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def run_gpt_prompt_memo_on_convo(persona, all_utt, test_input=None, verbose=False):
  def create_prompt_input(persona, all_utt, test_input=None):
    prompt_input = [all_utt, persona.scratch.name, persona.scratch.name, persona.scratch.name]
    return prompt_input

  def __func_clean_up(gpt_response, prompt=""):
    return gpt_response.split('"')[0].strip()

  def __func_validate(gpt_response, prompt=""):
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False

  def get_fail_safe():
    return "..."


  # ChatGPT Plugin ===========================================================
  def __chat_func_clean_up(gpt_response, prompt=""): ############
    return gpt_response.strip()

  def __chat_func_validate(gpt_response, prompt=""): ############
    try:
      __func_clean_up(gpt_response, prompt)
      return True
    except:
      return False


  print ("asdhfapsh8p9hfaiafdsi;ldfj as DEBUG 15") ########
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 15,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v3_ChatGPT/memo_on_convo_v1.txt" ########
  prompt_input = create_prompt_input(persona, all_utt)  ########
  prompt = generate_prompt(prompt_input, prompt_template)
  example_output = 'Jane Doe was interesting to talk to.' ########
  special_instruction = 'The output should ONLY contain a string that summarizes anything interesting that the agent may have noticed' ########
  fail_safe = get_fail_safe() ########
  output = ChatGPT_safe_generate_response(prompt, example_output, special_instruction, 3, fail_safe,
                                          __chat_func_validate, __chat_func_clean_up, True,
                                   model_hint="convo")
  if output != False:
    return output, [output, prompt, gpt_param, prompt_input, fail_safe]
  # ChatGPT Plugin ===========================================================
  # Fallback: always return fail_safe so caller never gets None
  return fail_safe, [fail_safe, prompt, gpt_param, prompt_input, fail_safe]

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  prompt_template = "persona/prompt_template/v2/memo_on_convo_v1.txt"
  prompt_input = create_prompt_input(persona, all_utt)
  prompt = generate_prompt(prompt_input, prompt_template)

  fail_safe = get_fail_safe()
  output = safe_generate_response(prompt, gpt_param, 5, fail_safe,
                                   __func_validate, __func_clean_up, cache=False)

  if debug or verbose:
    print_run_prompts(prompt_template, persona, gpt_param,
                      prompt_input, prompt, output)

  return output, [output, prompt, gpt_param, prompt_input, fail_safe]




def run_gpt_generate_safety_score(persona, comment, test_input=None, verbose=False):
  def create_prompt_input(comment, test_input=None):
    prompt_input = [comment]
    return prompt_input

  def __chat_func_clean_up(gpt_response, prompt=""):
    # YAML lane: "output: <int>" line; fall back to JSON (legacy)
    try:
      gpt_response = json.loads(gpt_response)
      return gpt_response["output"]
    except (json.JSONDecodeError, ValueError, TypeError, KeyError):
      pass
    for line in gpt_response.strip().splitlines():
      line = line.strip()
      if line.lower().startswith("output:"):
        try:
          return int(line[len("output:"):].strip())
        except ValueError:
          continue
    return None

  def __chat_func_validate(gpt_response, prompt=""):
    try:
      fields = ["output"]
      try:
        response = json.loads(gpt_response)
      except (json.JSONDecodeError, ValueError):
        # YAML shape: "output: <int>"
        return any(l.strip().lower().startswith("output:")
                   and l.strip()[len("output:"):].strip().isdigit()
                   for l in gpt_response.strip().splitlines())
      for field in fields:
        if field not in response:
          return False
      return True
    except:
      return False

  def get_fail_safe():
    return None

  print ("11")
  prompt_template = "persona/prompt_template/safety/anthromorphosization_v1.txt"
  prompt_input = create_prompt_input(comment)
  print ("22")
  prompt = generate_prompt(prompt_input, prompt_template)
  print (prompt)
  fail_safe = get_fail_safe()
  output = ChatGPT_safe_generate_response_OLD(prompt, 3, fail_safe,
                        __chat_func_validate, __chat_func_clean_up, verbose)
  print (output)

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  return output, [output, prompt, gpt_param, prompt_input, fail_safe]



def extract_first_json_dict(data_str):
    # Find the first occurrence of a JSON object within the string
    start_idx = data_str.find('{')
    end_idx = data_str.find('}', start_idx) + 1

    # Check if both start and end indices were found
    if start_idx == -1 or end_idx == 0:
        return None

    # Extract the first JSON dictionary
    json_str = data_str[start_idx:end_idx]

    try:
        # Attempt to parse the JSON data
        json_dict = json.loads(json_str)
        return json_dict
    except json.JSONDecodeError:
        # If parsing fails, return None
        return None


def run_gpt_generate_iterative_chat_utt(maze, init_persona, target_persona, retrieved, curr_context, curr_chat, test_input=None, verbose=False):
  def create_prompt_input(maze, init_persona, target_persona, retrieved, curr_context, curr_chat, test_input=None):
    persona = init_persona
    prev_convo_insert = "\n"
    if persona.a_mem.seq_chat:
      for i in persona.a_mem.seq_chat:
        if i.object == target_persona.scratch.name:
          v1 = int((persona.scratch.curr_time - i.created).total_seconds()/60)
          prev_convo_insert += f'{str(v1)} minutes ago, {persona.scratch.name} and {target_persona.scratch.name} were already {i.description} This context takes place after that conversation.'
          break
    if prev_convo_insert == "\n":
      prev_convo_insert = ""
    if persona.a_mem.seq_chat:
      if int((persona.scratch.curr_time - persona.a_mem.seq_chat[-1].created).total_seconds()/60) > 480:
        prev_convo_insert = ""
    print (prev_convo_insert)

    curr_sector = f"{maze.access_tile(persona.scratch.curr_tile)['sector']}"
    curr_arena= f"{maze.access_tile(persona.scratch.curr_tile)['arena']}"
    curr_location = f"{curr_arena} in {curr_sector}"

    # Each memory once: the three focal points find many of the same nodes
    # (45% of lines were exact repeats on n76) plus near-duplicate wordings.
    from persona.memory_structures.associative_memory import unique_nodes
    retrieved_str = ""
    for v in unique_nodes([v for vals in retrieved.values() for v in vals]):
      retrieved_str += f"- {v.description}\n"

    # 'Past Context:' only when there is one (it was an empty header in 99.5%
    # of utterance prompts).
    if prev_convo_insert.strip():
      prev_convo_insert = f"Past Context: \n{prev_convo_insert.strip()}\n\n"
    else:
      prev_convo_insert = ""

    convo_str = ""
    for i in curr_chat:
      convo_str += ": ".join(i) + "\n"
    if convo_str == "":
      convo_str = "[The conversation has not started yet -- start it!]"

    init_iss = f"Here is a brief description of {init_persona.scratch.name}.\n{init_persona.scratch.get_str_iss()}"

    try:
      from needs_env import urgent_need_note
      _urgent = urgent_need_note(init_persona)
      if _urgent:
        init_iss += f"\n{_urgent}"
    except Exception:
      pass

    # Inject resource context for conversing agents (Phase 3.3)
    if hasattr(maze, 'resource_manager') and maze.resource_manager is not None:
      try:
        resource_ctx = maze.resource_manager.get_str_resource_context(
          init_persona.name, init_persona.scratch.act_address or "")
        if resource_ctx:
          init_iss += f"\nResource situation: {resource_ctx}"
      except Exception:
        pass  # Fail silently - resource context is optional

    # AGENDA: the clock and what is coming up, so people say which day and
    # time they mean ("tomorrow at 5") and know what they have on.
    try:
      import agenda as _ag
      if _ag.enabled():
        init_iss += "\n" + _ag.time_context(init_persona.scratch, persona=init_persona, maze=maze)
        init_iss += ("\n" + _ag.ASK_WHEN_UNSURE)
        # ...and, right after the conversation, the question to ask (or the
        # answer to give) when a day/time was just left out. See agenda.ask_hint.
        _hint = _ag.chat_hints(curr_chat, init_persona.scratch.name,
                               init_persona.scratch, target_persona.scratch)
        if _hint and curr_chat:
          convo_str += "\n" + _hint + "\n"
    except Exception:
      pass

    prompt_input = [init_iss, init_persona.scratch.name, retrieved_str, prev_convo_insert,
      curr_location, curr_context, init_persona.scratch.name, target_persona.scratch.name,
      convo_str, init_persona.scratch.name, target_persona.scratch.name,
      init_persona.scratch.name, init_persona.scratch.name,
      init_persona.scratch.name
      ]
    return prompt_input

  def __chat_func_clean_up(gpt_response, prompt=""):
    # YAML lane (Oct 2026): grammar is still free_form for this seam — the
    # template instructs a two-line YAML block:
    #   utterance: <text>
    #   end: <bool>
    # Parse that first; fall back to the legacy JSON dict; last resort plain
    # text (the utterance itself).

    def _strip_schema_leakage(text):
      """Remove prompt schema artifacts that leak into utterances."""
      if not text:
        return text
      # Strip anything after "Did the conversation end" (schema leak)
      for marker in ["Did the conversation end", '"Did the conversation']:
        if marker in text:
          text = text.split(marker)[0]
      # Strip persona name prefix pattern like '"PersonaName": ' at start
      import re
      text = re.sub(r'^["\']?[A-Z][a-zA-Z\s]+["\']?\s*:\s*["\']?', '', text.strip())
      # Strip surrounding quotes
      text = text.strip().strip('"').strip("'").strip()
      return text

    # YAML shape: leading "utterance:" line + "end:" line
    stripped = gpt_response.strip()
    if stripped.lower().startswith("utterance"):
      utterance, end_val = "", False
      for line in stripped.splitlines():
        line = line.strip()
        if line.lower().startswith("utterance:"):
          utterance = line[len("utterance:"):].strip().strip('"').strip("'").strip()
        elif line.lower().startswith("end:"):
          end_val = line[len("end:"):].strip().strip('"').strip("'").lower() == "true"
      if utterance:
        return {"utterance": _strip_schema_leakage(utterance), "end": end_val}

    parsed = extract_first_json_dict(gpt_response)
    if parsed is None or not isinstance(parsed, dict):
      # Plain text - clean up and use as utterance
      cleaned_text = _strip_schema_leakage(gpt_response.strip())
      return {"utterance": cleaned_text or "...", "end": False}

    cleaned_dict = dict()
    cleaned = list(parsed.values())
    utterance = str(cleaned[0]) if cleaned else "..."
    # Clean schema leakage from parsed utterance too
    cleaned_dict["utterance"] = _strip_schema_leakage(utterance)

    # Check for end signal - support both old format and new "end" key
    cleaned_dict["end"] = False
    if "end" in parsed:
      end_val = parsed["end"]
      cleaned_dict["end"] = end_val in [True, "true", "True"]
    elif len(cleaned) >= 2:
      cleaned_dict["end"] = True
      if "f" in str(cleaned[1]).lower() or cleaned[1] in [False, "false", "False"]:
        cleaned_dict["end"] = False
    return cleaned_dict

  def __chat_func_validate(gpt_response, prompt=""):
    try:
      return bool(gpt_response and gpt_response.strip())
    except:
      return False

  def get_fail_safe():
    cleaned_dict = dict()
    cleaned_dict["utterance"] = "..."
    cleaned_dict["end"] = False
    return cleaned_dict

  print ("11")
  prompt_template = "persona/prompt_template/v3_ChatGPT/iterative_convo_v1.txt"
  prompt_input = create_prompt_input(maze, init_persona, target_persona, retrieved, curr_context, curr_chat)
  print ("22")
  prompt = generate_prompt(prompt_input, prompt_template)
  print (prompt)
  fail_safe = get_fail_safe()
  output = ChatGPT_safe_generate_response_OLD(prompt, 3, fail_safe,
                        __chat_func_validate, __chat_func_clean_up, verbose)
  print (output)

  gpt_param = {"engine": "text-davinci-003", "max_tokens": 50,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  return output, [output, prompt, gpt_param, prompt_input, fail_safe]





















##############################################################################
# ARTIFACT CREATION AND INTERACTION PROMPTS
##############################################################################

def run_gpt_prompt_create_artifact(persona, artifact_type, act_description,
                                    verbose=False):
  """
  Given a persona creating an artifact, generate the artifact's properties.

  INPUT:
    persona: The Persona class instance
    artifact_type: str like "book", "painting", "meal", etc.
    act_description: str describing what the persona is doing
  OUTPUT:
    A dict with keys: name, description, content_summary, quality
  """
  iss = f"{persona.scratch.name} is {persona.scratch.age} years old."
  iss += f" {persona.scratch.innate}"
  iss += f" {persona.scratch.learned}"
  iss += f" Currently: {persona.scratch.currently}"

  prompt = f"""{iss}

{persona.scratch.name} is currently {act_description}.

This action results in creating a {artifact_type}. Based on {persona.scratch.name}'s personality, skills, and what they are doing, describe the {artifact_type} they create.

Respond with exactly 4 lines, separated by |||:
1. A creative name/title for the {artifact_type}
2. A one-sentence description of the {artifact_type}
3. A 1-2 sentence summary of the content or nature of the {artifact_type}
4. A quality score from 1-10 (where 10 is masterpiece quality, consider the persona's relevant skills and traits)

Example format:
Sunrise Over the Valley|||A vibrant landscape painting capturing the morning light|||The painting uses warm oranges and golds to depict the valley at dawn, with careful attention to light and shadow|||7

Your response:"""

  try:
    response = ChatGPT_request(prompt)
    parts = [p.strip() for p in response.split("|||")]
    # FIX (weak-lane parsing): lane models sometimes emit a single "|" before
    # the quality score ("...dawn|||7" -> "...moments. |8/10"). Fall back to
    # splitting on any pipe so the creative fields aren't thrown away.
    if len(parts) < 4:
      alt = [p.strip() for p in response.split("|") if p.strip()]
      if len(alt) >= 4:
        parts = alt
    if len(parts) >= 4:
      quality = 5  # default
      try:
        import re as _re
        m = _re.search(r"\d+", parts[3])
        if m:
          quality = max(1, min(10, int(m.group())))
      except (ValueError, IndexError):
        pass
      return {
        # cap length; collapse a stuttered word ("Midnight Midnight Croissant")
        "name": re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", parts[0], flags=re.I)[:100],
        "description": parts[1][:200],
        "content_summary": parts[2][:300],
        "quality": quality,
      }
  except Exception as e:
    if verbose:
      print(f"[run_gpt_prompt_create_artifact] Error: {e}")

  # Fail safe
  return {
    "name": f"{persona.scratch.name}'s {artifact_type}",
    "description": f"A {artifact_type} created by {persona.scratch.name}.",
    "content_summary": f"{persona.scratch.name} made this {artifact_type} while {act_description}.",
    "quality": 5,
  }


def run_gpt_prompt_artifact_reaction(persona, artifact, verbose=False):
  """
  Given a persona interacting with an artifact, generate their thought/reaction.

  INPUT:
    persona: The Persona class instance
    artifact: dict with artifact properties (name, type, description, content_summary, creator)
  OUTPUT:
    A string thought/reaction (1-2 sentences)
  """
  iss = f"{persona.scratch.name} is {persona.scratch.age} years old."
  iss += f" {persona.scratch.innate}"
  iss += f" {persona.scratch.learned}"

  interaction_verb = {
    "book": "reading",
    "painting": "looking at",
    "meal": "eating",
    "letter": "reading",
    "song": "listening to",
    "invention": "examining",
  }.get(artifact.get("type", ""), "experiencing")

  prompt = f"""{iss}

{persona.scratch.name} is {interaction_verb} "{artifact['name']}", a {artifact['type']} created by {artifact['creator']}.

About this {artifact['type']}: {artifact.get('description', '')}
{artifact.get('content_summary', '')}

What is {persona.scratch.name}'s honest reaction or thought about this {artifact['type']}? Write a single 1-2 sentence thought from {persona.scratch.name}'s perspective. Be specific and personal based on their personality.

{persona.scratch.name}'s thought:"""

  try:
    response = ChatGPT_request(prompt)
    if response and response.strip() and "ERROR" not in response:
      thought = response.strip()
      if len(thought) > 200:
        thought = thought[:197] + "..."
      return thought
  except Exception as e:
    if verbose:
      print(f"[run_gpt_prompt_artifact_reaction] Error: {e}")

  return (f"{persona.scratch.name} found {artifact['creator']}'s "
          f"{artifact.get('type', 'creation')} interesting.")


def run_gpt_prompt_typewriter(persona, act_description, verbose=False):
  """
  Generate formatted text document content for the Typewriter tool.

  INPUT:
    persona: The Persona class instance
    act_description: The action description (e.g., "typing a letter")
  OUTPUT:
    A string containing the formatted document text
  """
  iss = persona.scratch.get_str_iss() if hasattr(persona.scratch, 'get_str_iss') else ""
  name = persona.scratch.name

  prompt = f"""{name} is {act_description}.

About {name}: {iss}

Write the complete text of the document {name} is typing.
- If it's a letter: include proper salutation and signature
- If it's a document: format appropriately for the document type
- Write in {name}'s voice and personality
- 150-300 words
- No meta-commentary, just the document itself

Document text:"""

  try:
    # Was "from gpt_structure import ..." — that module lives in this
    # package, so the bare import always raised and EVERY typewriter document
    # (1,032 of them) was the fallback placeholder.
    from persona.prompt_template.gpt_structure import (
        _llama_cpp_generate, USE_LLAMA_CPP, _ollama_generate)
    if USE_LLAMA_CPP:
      response = _llama_cpp_generate(prompt, free_form=True)
    else:
      response = _ollama_generate(prompt, free_form=True)

    if response and response.strip():
      content = response.strip()
      if len(content) > 1000:
        content = content[:997] + "..."
      return content
  except Exception as e:
    if verbose:
      print(f"[run_gpt_prompt_typewriter] Error: {e}")

  doc_type = "letter" if "letter" in act_description.lower() else "document"
  return f"[{name}'s {doc_type} - content generation unavailable]"


def pin_commitments_enabled():
  """Commitment pinning (fix 4) is on unless GA_PIN_COMMITMENTS=0 or the
  legacy chat-replan switch is set."""
  return (os.environ.get("GA_PIN_COMMITMENTS", "1") != "0"
          and os.environ.get("GA_CHAT_REPLAN_LEGACY", "0") != "1")


_COMMIT_RE = re.compile(
  r'^\W*(\d{1,2})(?::(\d{2}))?\s*([ap])?\.?m?\.?\s*\|\s*(\d{1,4})\s*(?:min\w*)?\s*\|\s*(.+?)\s*$',
  re.I)


_NUM = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_TIME_CUE = re.compile(
  r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:a\.?m|p\.?m|o'?clock)\b|"
  r"\b" + _NUM + r"\s*(?:o'?clock|a\.?m|p\.?m)\b|"
  r"\bbetween\s+(?:\d{1,2}|" + _NUM + r")\b|\bat\s+(?:\d{1,2}|" + _NUM + r")\b|"
  r"\b(?:noon|midnight|tonight|this (?:evening|afternoon))\b", re.I)


def has_time_cue(text):
  """Cheap gate: a commitment needs an explicit time of day in the chat."""
  return bool(_TIME_CUE.search(str(text)))


_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven",
          "eight", "nine", "ten", "eleven"]


def hour_in_text(start_min, text):
  """True if the chat itself mentions the pinned hour (digit or number word,
  12h or 24h). Small models invent a default like 17:00 otherwise."""
  h24 = start_min // 60
  h12 = h24 % 12 or 12
  t = str(text).lower()
  pats = [rf"\b{h12}\b", rf"\b{h24}\b", rf"\b{_WORDS[h12 % 12]}\b"]
  return any(re.search(p, t) for p in pats)


def accept_commitment(start, now_min, transcript):
  """Final gate for a parsed commitment. Returns the (possibly PM-corrected)
  start minute, or None to drop it."""
  # a bare "five" is read as 05:00 by small models; if that is already past,
  # the speaker meant the afternoon/evening
  if start < now_min + 10 and start < 7 * 60:
    start += 720
  if start < now_min + 10 or start >= 1440 - 5:
    return None
  if not hour_in_text(start, transcript):
    return None
  return start


def parse_commitments(text):
  """Parse 'HH:MM | minutes | activity' lines into (start_min, dur, text).
  Tolerates markdown bullets, am/pm, and NONE."""
  out = []
  for line in str(text).replace("*", "").splitlines():
    line = re.sub(r"^\s*[-•]\s*", "", line)
    m = _COMMIT_RE.match(line)
    if not m:
      continue
    h = int(m.group(1)); mi = int(m.group(2) or 0)
    ap = (m.group(3) or "").lower()
    if ap == "p" and h < 12: h += 12
    if ap == "a" and h == 12: h = 0
    dur = int(m.group(4)); act = m.group(5).strip()
    if not (0 <= h <= 23 and 0 <= mi <= 59 and 5 <= dur <= 600 and act):
      continue
    if act.upper() == "NONE":
      continue
    out.append((h * 60 + mi, dur, " ".join(act.replace("(", ",").replace(")", "").split())[:140]))
  return out


def pin_commitment(schedule, start_min, dur_min, text):
  """Write [text, dur_min] into <schedule> ([[task, minutes], ...]) at the
  absolute minute-of-day <start_min>. Items it overlaps are trimmed or split,
  so the total length is unchanged. Returns a new list."""
  total = sum(d for _, d in schedule)
  start = max(0, min(start_min, total - 5))
  end = min(start + dur_min, total)
  out, t = [], 0
  inserted = False
  for task, d in schedule:
    a, b = t, t + d
    t = b
    if b <= start or a >= end:
      if a >= end and not inserted:
        out.append([text, end - start]); inserted = True
      out.append([task, d])
      continue
    if a < start:
      out.append([task, start - a])
    if not inserted:
      out.append([text, end - start]); inserted = True
    if b > end:
      out.append([task, b - end])
  if not inserted:
    out.append([text, end - start])
  return out


def run_gpt_prompt_commitments(persona, transcript, test_input=None, verbose=False):
  """Ask the LLM which same-day commitments <persona> made in a chat."""
  def __func_clean_up(gpt_response, prompt=""):
    return parse_commitments(gpt_response)

  if not has_time_cue(transcript):
    return []

  def __func_validate(gpt_response, prompt=""):
    t = str(gpt_response).strip()
    if not t: return False
    if t.upper().strip(". ").endswith("NONE") and "|" not in t: return True
    return bool(parse_commitments(t))

  prompt_input = test_input or [
    persona.scratch.name,
    persona.scratch.curr_time.strftime("%A %B %d, %I:%M %p"),
    transcript[-1800:]]
  prompt = generate_prompt(prompt_input, "persona/prompt_template/v2/commitment_extract_v1.txt")
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 120,
               "temperature": 0, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}
  output = safe_generate_response(prompt, gpt_param, 3, [],
                                  __func_validate, __func_clean_up,
                                  model_hint="commitments")
  return output


def run_gpt_prompt_choose_activity(persona, sched_item, sched_next, pulls):
  """GA_FREE_CHOICE: the agent decides what to do for the next block. Its
  schedule item is a STRONG SUGGESTION (option 0); the pulls are the things
  the town offers or its body asks for (jobs, civic tasks, groceries, a
  luxury, a drive); it may also do something of its own. Returns
  {"choice": 0 | k | "own", "activity": str, "minutes": int, "why": str} or
  None when the model's answer cannot be parsed (the caller then behaves as
  before: schedule first)."""
  s = persona.scratch
  name = s.get_str_name()
  first = s.get_str_firstname()
  now = s.curr_time
  parts = [s.get_str_iss()]
  try:
    parts.append(f"Current physical/emotional state: {s.get_str_needs_summary()}")
    fin = s.get_str_financial_summary()
    if fin:
      parts.append(fin)
  except Exception:
    pass
  try:
    from persona.cognitive_modules import lessons as _lessons
    if _lessons.enabled():
      txt = _lessons.render(s, now)
      if txt:
        parts.append(txt)
  except Exception:
    pass
  try:
    recent = [e.description for e in persona.a_mem.seq_event[-3:]]
    if recent:
      parts.append("Recently " + first + " noticed: " + " | ".join(recent))
  except Exception:
    pass
  _agenda_notes = getattr(s, "_agenda_pull_notes", None) or {}
  try:
    import agenda as _ag
    if _ag.enabled():
      _view = _ag.render(s, now, limit=4)
      if _view:
        parts.append(f"{first}'s agenda (events {first} knows about):\n{_view}")
  except Exception:
    pass
  where = (s.act_address or "").split(":")[1:3]
  opts = [f"0. Follow the plan: {sched_item}"
          + (f" (next on the plan: {sched_next})" if sched_next else "")]
  def _pull_note(g):
    # What the pull is worth, so skipping it is an informed choice (free
    # choice run 1: 5 of 5 shift workers skipped work and went unpaid).
    try:
      import economy as _eco
      low = g.lower()
      if low.startswith("working a shift at"):
        return (f"{g} (your job: the wage is paid at 10 PM only if you are on "
                f"site {int(_eco.MIN_SHIFT_PRESENCE_MIN)}+ minutes; skipping "
                f"the shift means no pay today)")
      for t in _eco.CIVIC_TASKS.values():
        if low.startswith(t["name"].lower()):
          return (f"{g} (community work: ${t['rate']:.0f}/hour paid at 10 PM "
                  f"if you are there {int(_eco.CIVIC_PRESENCE_MIN)}+ minutes)")
    except Exception:
      pass
    return g
  for k, g in enumerate(pulls, 1):
    opts.append(f"{k}. {_agenda_notes.get(g) or _pull_note(g)}")
  prompt = (
    "\n".join(p for p in parts if p) + "\n\n"
    f"It is {now.strftime('%A %H:%M')}. {first} is at {' / '.join(where) or 'home'}.\n"
    f"{first} planned this morning to do: {sched_item}. That plan is a strong "
    f"suggestion, but {first} is free to do something else if it fits "
    f"{s.get_str_firstname()}'s state, money, mood or an opportunity better.\n\n"
    "Options for the next while:\n" + "\n".join(opts) + "\n"
    f"X. Something else of {first}'s own choosing\n\n"
    + ("An event on your agenda that is about to start or under way is "
       "something you were invited to or promised; going needs no special "
       "reason, and so does staying away (say why). " if _agenda_notes else "") +
    "Default to option 0: the plan is what the day is built around, and "
    "other people and jobs depend on it. Choose a numbered pull when it "
    "applies. Choose X ONLY for a concrete reason: a need that is low, an "
    "opportunity, a promise, or a specific person or task that matters more "
    "right now. A mood, restlessness, wanting a break, or a generic walk, "
    "coffee or 'review' is NOT a reason. Answer in this exact format:\n"
    "choice: <0, a number, or X>\n"
    "activity: <only if X: a specific action with its purpose, e.g. "
    "'asking Maria about the mural deadline'>\n"
    "minutes: <15 to 120>\n"
    "why: <one short sentence naming the concrete reason>")
  gpt_param = {"engine": "text-davinci-002", "max_tokens": 120,
               "temperature": 0.3, "top_p": 1, "stream": False,
               "frequency_penalty": 0, "presence_penalty": 0, "stop": None}

  def _parse(resp):
    t = str(resp)
    m = re.search(r"choice\s*[:=]\s*(\w+)", t, re.I)
    if not m:
      return None
    tok = m.group(1).upper()
    if tok == "X":
      a = re.search(r"activity\s*[:=]\s*(.+)", t, re.I)
      act = a.group(1).strip().strip("'\"") if a else ""
      if not act or act.startswith("<"):
        return None
      choice = "own"
    elif tok.isdigit() and 0 <= int(tok) <= len(pulls):
      choice, act = int(tok), ""
    else:
      return None
    mm = re.search(r"minutes\s*[:=]\s*(\d+)", t, re.I)
    mins = max(15, min(120, int(mm.group(1)))) if mm else 30
    w = re.search(r"why\s*[:=]\s*(.+)", t, re.I)
    return {"choice": choice, "activity": act, "minutes": mins,
            "why": w.group(1).strip() if w else ""}

  # GA_CHOICE_LAYA=1: laya decides comply / pull / own (the rebellion dial is
  # GA_CHOICE_LAYA_THR); the LLM only writes the activity text when laya says
  # "own", and is the fallback whenever laya is unavailable.
  if os.environ.get("GA_CHOICE_LAYA", "1") == "1":
    try:
      from persona.prompt_template.laya_choose import decide as _lc_decide
      lc = _lc_decide(prompt, name)
      if lc is not None:
        if lc["choice"] == 0:
          return {"choice": 0, "activity": "", "minutes": 30,
                  "why": f"laya: follow the plan (p_dev {lc['p_dev']:.2f})"}
        if lc["choice"] != "own":
          return {"choice": lc["choice"], "activity": "", "minutes": 30,
                  "why": f"laya: pull {lc['choice']} (p_dev {lc['p_dev']:.2f})"}
        forced = prompt.split("Default to option 0")[0] + (
          f"{first} has decided to do something of {first}'s own. Answer in this "
          "exact format:\nchoice: X\nactivity: <a specific action with its "
          "purpose>\nminutes: <15 to 120>\nwhy: <one short sentence>")
        o2 = safe_generate_response(
          forced, gpt_param, 2, None,
          lambda r, prompt="": _parse(r) is not None,
          lambda r, prompt="": _parse(r),
          free_form=True, cache=False, model_hint="decision")
        if isinstance(o2, dict) and o2.get("choice") == "own":
          o2["why"] = f"laya: own (p_dev {lc['p_dev']:.2f}) — {o2.get('why', '')}"
          return o2
        return {"choice": 0, "activity": "", "minutes": 30,
                "why": "laya said own but no activity came back; following the plan"}
    except Exception:
      pass
  out = safe_generate_response(
    prompt, gpt_param, 2, None,
    lambda r, prompt="": _parse(r) is not None,
    lambda r, prompt="": _parse(r),
    free_form=True, cache=False, model_hint="decision")
  return out if isinstance(out, dict) else None
