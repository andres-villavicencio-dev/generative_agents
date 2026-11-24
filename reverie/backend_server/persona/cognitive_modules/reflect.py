"""
Author: Joon Sung Park (joonspk@stanford.edu)

File: reflect.py
Description: This defines the "Reflect" module for generative agents. 
"""
import os
import sys
sys.path.append('../../')

import datetime
import random

from numpy import dot
from numpy.linalg import norm

# GA_INSIGHT_N (default 3, Nov 2026): insights requested per reflection call.
# The SFT model obeys the number in the prompt; A/B on 24 real n77 insight
# prompts: 5 -> 3 lines cut output tokens 29% and call latency 29%, with
# 24/24 valid evidence format (vs 23/24 at 5). Set =5 to restore the old
# behaviour. Reflection still fires at the same cadence; each call just
# produces fewer, non-redundant thoughts.
INSIGHT_N_DEFAULT = 3


def insight_n():
  return int(os.environ.get("GA_INSIGHT_N", str(INSIGHT_N_DEFAULT)))


from global_methods import *
from persona.prompt_template.run_gpt_prompt import *
from persona.prompt_template.gpt_structure import *
from persona.cognitive_modules.retrieve import *

def generate_focal_points(persona, n=3): 
  if debug: print ("GNS FUNCTION: <generate_focal_points>")
  
  nodes = [[i.last_accessed, i]
            for i in persona.a_mem.seq_event + persona.a_mem.seq_thought
            if "idle" not in i.embedding_key]

  nodes = sorted(nodes, key=lambda x: x[0])
  nodes = [i for created, i in nodes]

  # Deduplicate by embedding_key, keeping last (most recent) occurrence.
  seen = set()
  unique_nodes = []
  for node in reversed(nodes[-1*persona.scratch.importance_ele_n:]):
    if node.embedding_key not in seen:
      seen.add(node.embedding_key)
      unique_nodes.append(node)
  unique_nodes.reverse()
  # Cap to prevent prompt bloat on long-running sims.
  unique_nodes = unique_nodes[-100:]

  statements = ""
  for node in unique_nodes:
    statements += node.embedding_key + "\n"

  return run_gpt_prompt_focal_pt(persona, statements, n)[0]


def generate_insights_and_evidence(persona, nodes, n=5): 
  if debug: print ("GNS FUNCTION: <generate_insights_and_evidence>")

  statements = ""
  for count, node in enumerate(nodes): 
    statements += f'{str(count)}. {node.embedding_key}\n'

  ret = run_gpt_prompt_insight_and_guidance(persona, statements, n)[0]

  print (ret)
  try: 

    for thought, evi_raw in ret.items(): 
      evidence_node_id = [nodes[i].node_id for i in evi_raw]
      ret[thought] = evidence_node_id
    return ret
  except: 
    return {"this is blank": "node_1"} 


def generate_action_event_triple(act_desp, persona):
  # Shared implementation (regex parse + bounded LLM-fallback cache) lives in plan
  from persona.cognitive_modules.plan import generate_action_event_triple as _gaet
  return _gaet(act_desp, persona)


POIGNANCY_KEYWORDS = {
  1: ["idle", "sleeping", "napping", "resting", "sitting", "standing",
      "waiting", "brushing teeth", "making bed", "getting dressed",
      "waking up", "morning routine"],
  2: ["eating", "breakfast", "lunch", "dinner", "cooking", "drinking",
      "coffee", "tea", "walking", "showering", "bathing", "cleaning",
      "reading", "watching", "browsing", "listening"],
  3: ["working", "studying", "writing", "typing", "organizing",
      "shopping", "exercising", "gardening", "painting"],
  5: ["conversation", "discussing", "talking about", "meeting",
      "helping", "teaching", "planning", "creating"],
  6: ["arguing", "disagreeing", "apologizing", "confessing",
      "surprising", "celebrating"],
  8: ["love", "heartbreak", "fired", "hired", "promoted",
      "emergency", "accident", "illness"],
  9: ["break up", "proposal", "death", "birth", "college acceptance",
      "betrayal", "major fight"],
}

def _score_poignancy(description):
  desc = description.lower()
  for score in sorted(POIGNANCY_KEYWORDS.keys(), reverse=True):
    for keyword in POIGNANCY_KEYWORDS[score]:
      if keyword in desc:
        return score
  return None


def generate_poig_score(persona, event_type, description):
  if debug: print ("GNS FUNCTION: <generate_poig_score>")

  if "is idle" in description:
    return 1

  score = _score_poignancy(description)
  if score is not None:
    return score

  if event_type == "event" or event_type == "thought":
    # Laya v3 fast path (Sep 2026 promotion — gold-standard scorer, :8018).
    if __import__('os').environ.get("GA_LAYA_POIGNANCY", "0") == "1":
      try:
        from persona.prompt_template.laya_scoring import laya_score_poignancy
        ls, lc = laya_score_poignancy(persona.scratch.name,
                                      persona.scratch.get_str_iss(), description)
        if ls is not None:
          return ls
      except Exception as _laya_err:
        print(f"[LAYA] poignancy fast path error ({_laya_err}) — cascading")
    # Cloud Jev teacher path — harvested answers feed the v3 training set.
    if __import__('os').environ.get("GA_CLOUDJEV", "0") == "1":
      try:
        from persona.prompt_template.cloudjev_scoring import cloudjev_score_poignancy
        cs, cc = cloudjev_score_poignancy(persona.scratch.name,
                                          persona.scratch.get_str_iss(), description)
        if cs is not None:
          return cs
      except Exception as _cloud_err:
        print(f"[CLOUDJEV] poignancy fast path error ({_cloud_err}) — cascading")
    # Rizzo fast path: same cascade as perceive.py (events AND thoughts).
    from persona.prompt_template.rizzo_scoring import rizzo_score_poignancy
    rs, rc = rizzo_score_poignancy(persona.scratch.name,
                                   persona.scratch.get_str_iss(), description)
    if rs is not None:
      return rs
    return run_gpt_prompt_event_poignancy(persona, description)[0]
  elif event_type == "chat":
    return run_gpt_prompt_chat_poignancy(persona,
                           persona.scratch.act_description)[0]


def _dead_anchor_reflect():
  return 0



def generate_planning_thought_on_convo(persona, all_utt):
  if debug: print ("GNS FUNCTION: <generate_planning_thought_on_convo>")
  return run_gpt_prompt_planning_thought_on_convo(persona, all_utt)[0]


def generate_memo_on_convo(persona, all_utt):
  if debug: print ("GNS FUNCTION: <generate_memo_on_convo>")
  return run_gpt_prompt_memo_on_convo(persona, all_utt)[0]




def run_reflect(persona):
  """
  Run the actual reflection. We generate the focal points, retrieve any 
  relevant nodes, and generate thoughts and insights. 

  INPUT: 
    persona: Current Persona object
  Output: 
    None
  """
  # Reflection requires certain focal points. Generate that first. 
  focal_points = generate_focal_points(persona, 3)
  # FIX (reflection wedge): belt-and-braces — focal points must be strings.
  focal_points = [fp if isinstance(fp, str)
                  else (" ".join(str(v) for v in fp.values())
                        if isinstance(fp, dict) else str(fp))
                  for fp in (focal_points or [])]
  focal_points = [fp for fp in focal_points if fp.strip()]
  if not focal_points:
    print(f"[reflect] {persona.name}: no usable focal points — skipping")
    return
  # Retrieve the relevant Nodes object for each of the focal points. 
  # <retrieved> has keys of focal points, and values of the associated Nodes. 
  retrieved = new_retrieve(persona, focal_points)
  # FIX (memory flood): duplicate nodes (same embedding_key) crowd the
  # insight prompt — Rajiv's was 30x the same painting line. Dedup.
  for fp in list(retrieved.keys()):
    seen, uniq = set(), []
    for node in retrieved[fp]:
      if node.embedding_key not in seen:
        seen.add(node.embedding_key)
        uniq.append(node)
    retrieved[fp] = uniq

  # For each of the focal points, generate thoughts and save it in the 
  # agent's memory. 
  for focal_pt, nodes in retrieved.items(): 
    xx = [i.embedding_key for i in nodes]
    for xxx in xx: print (xxx)

    thoughts = generate_insights_and_evidence(persona, nodes, insight_n())
    for thought, evidence in thoughts.items(): 
      created = persona.scratch.curr_time
      if persona.a_mem.is_dup_thought(created, thought):
        continue                 # rejected anyway: skip triple/poignancy/embedding
      expiration = persona.scratch.curr_time + datetime.timedelta(days=30)
      s, p, o = generate_action_event_triple(thought, persona)
      keywords = set([s, p, o])
      thought_poignancy = generate_poig_score(persona, "thought", thought)
      thought_embedding_pair = (thought, get_embedding(thought))

      persona.a_mem.add_thought(created, expiration, s, p, o, 
                                thought, keywords, thought_poignancy, 
                                thought_embedding_pair, evidence)


def reflection_trigger(persona): 
  """
  Given the current persona, determine whether the persona should run a 
  reflection. 
  
  Our current implementation checks for whether the sum of the new importance
  measure has reached the set (hyper-parameter) threshold.

  INPUT: 
    persona: Current Persona object
  Output: 
    True if we are running a new reflection. 
    False otherwise. 
  """
  print (persona.scratch.name, "persona.scratch.importance_trigger_curr::", persona.scratch.importance_trigger_curr)
  print (persona.scratch.importance_trigger_max)

  if (persona.scratch.importance_trigger_curr <= 0 and 
      [] != persona.a_mem.seq_event + persona.a_mem.seq_thought): 
    return True 
  return False


def reset_reflection_counter(persona): 
  """
  We reset the counters used for the reflection trigger. 

  INPUT: 
    persona: Current Persona object
  Output: 
    None
  """
  persona_imt_max = persona.scratch.importance_trigger_max
  persona.scratch.importance_trigger_curr = persona_imt_max
  persona.scratch.importance_ele_n = 0


def _reflect_on_convo(persona, chatting_with, chat_rows):
  """Write the planning thought + memo for a just-finished conversation."""
  all_utt = ""
  if chat_rows: 
    for row in chat_rows:  
      all_utt += f"{row[0]}: {row[1]}\n"

  # planning_thought = generate_planning_thought_on_convo(persona, all_utt)
  # print ("init planning: aosdhfpaoisdh90m     ::", f"For {persona.scratch.name}'s planning: {planning_thought}")
  # planning_thought = generate_planning_thought_on_convo(target_persona, all_utt)
  # print ("target planning: aosdhfpaodish90m     ::", f"For {target_persona.scratch.name}'s planning: {planning_thought}")

  # memo_thought = generate_memo_on_convo(persona, all_utt)
  # print ("init memo: aosdhfpaoisdh90m     ::", f"For {persona.scratch.name} {memo_thought}")
  # memo_thought = generate_memo_on_convo(target_persona, all_utt)
  # print ("target memo: aosdhfpsaoish90m     ::", f"For {target_persona.scratch.name} {memo_thought}")
  

  # make sure you set the fillings as well

  # print (persona.a_mem.get_last_chat(chatting_with).node_id)

  _last_chat = persona.a_mem.get_last_chat(chatting_with)
  # get_last_chat returns False when no chat history exists with the
  # partner — can happen when scratch.chatting_with is stale (the convo
  # partner never stored a chat, e.g. interrupted mid-save). Build the
  # evidence list from what exists instead of crashing on .node_id.
  if _last_chat:
    evidence = [_last_chat.node_id]
  else:
    # no chat with the partner: fall back to the most recent memory
    # nodes as evidence for the thought (newest first by created)
    _recent = sorted(persona.a_mem.id_to_node.items(),
                     key=lambda kv: kv[1].created, reverse=True)[:2]
    evidence = [nid for nid, _ in _recent]

  planning_thought = str(generate_planning_thought_on_convo(persona, all_utt) or "").strip()
  if planning_thought:           # an empty reply stored "For X's planning: " (n76: 4)
    _store_convo_thought(persona,
                         f"For {persona.scratch.name}'s planning: {planning_thought}",
                         evidence)

  memo_thought = str(generate_memo_on_convo(persona, all_utt) or "").strip()
  if memo_thought:
    memo_thought = _memo_with_name(persona.scratch.name, memo_thought)
    if not persona.a_mem.is_dup_thought(persona.scratch.curr_time, memo_thought):
      _store_convo_thought(persona, memo_thought, evidence)

  if pin_commitments_enabled():
    _pin_chat_commitments(persona, all_utt)

  # AGENDA tool loop (GA_AGENDA, default on): the agent records events it heard
  # about or arranged, for any date, with real tool calls. Fail-open.
  try:
    import schedule_tools as _st
    _st.chat_tick(persona, all_utt)
  except Exception as _st_err:
    print(f"[Agenda] {persona.scratch.name} chat tick skipped: {_st_err!r}")


def _memo_with_name(name, memo):
  """The memo prompt ends with the agent's name for the model to continue
  ("<name> found ..."), but the chat model usually writes a whole sentence,
  so the old unconditional prefix gave "Klaus Mueller Klaus Mueller found"
  (in 46% of utterance prompts) or "Yuriko Yamamoto Rajiv Patel was". Add
  the name only when the reply continues the sentence (starts lowercase)."""
  memo = memo.strip().strip('"').strip()
  return f"{name} {memo}" if memo[:1].islower() else memo


def _store_convo_thought(persona, thought, evidence):
  created = persona.scratch.curr_time
  expiration = persona.scratch.curr_time + datetime.timedelta(days=30)
  s, p, o = generate_action_event_triple(thought, persona)
  keywords = set([s, p, o])
  thought_poignancy = generate_poig_score(persona, "thought", thought)
  thought_embedding_pair = (thought, get_embedding(thought))
  persona.a_mem.add_thought(created, expiration, s, p, o, 
                            thought, keywords, thought_poignancy, 
                            thought_embedding_pair, evidence)


def _pin_chat_commitments(persona, transcript):
  """Pin promises made in a chat (e.g. 'I'll be there 5-7 PM') into
  f_daily_schedule at their absolute time, keeping the day at 1440 min."""
  if not transcript.strip():
    return
  try:
    now = persona.scratch.curr_time
    now_min = now.hour * 60 + now.minute
    for start, dur, act in run_gpt_prompt_commitments(persona, transcript):
      start = accept_commitment(start, now_min, transcript)
      if start is None:
        continue
      sched = persona.scratch.f_daily_schedule
      persona.scratch.f_daily_schedule = pin_commitment(sched, start, dur, act)
      print(f"[PinCommit] {persona.scratch.name} {start//60:02d}:{start%60:02d} "
            f"{dur}m {act} total={sum(d for _, d in persona.scratch.f_daily_schedule)}m")
  except Exception as e:
    print(f"[PinCommit] {persona.scratch.name} skipped: {e!r}")


def reflect(persona):
  """
  The main reflection module for the persona. We first check if the trigger 
  conditions are met, and if so, run the reflection and reset any of the 
  relevant counters. 

  INPUT: 
    persona: Current Persona object
  Output: 
    None
  """
  if reflection_trigger(persona): 
    run_reflect(persona)
    reset_reflection_counter(persona)



  # print (persona.scratch.name, "al;sdhfjlsad", persona.scratch.chatting_end_time)
  if os.environ.get("GA_CHAT_REPLAN_LEGACY", "0") == "1":
    # legacy: only the single step where curr_time + 10s == chatting_end_time
    if (persona.scratch.chatting_end_time and persona.scratch.curr_time
        + datetime.timedelta(0, 10) == persona.scratch.chatting_end_time):
      _reflect_on_convo(persona, persona.scratch.chatting_with,
                        persona.scratch.chat)
    return

  # A conversation that was cleared before its exact end tick (clock jump,
  # next action started first) was stashed by Scratch.stash_unreflected_chat.
  pending = getattr(persona.scratch, "_pending_convo_reflect", None)
  if pending:
    persona.scratch._pending_convo_reflect = None
    persona.scratch._reflected_chat_end = pending[2]
    _reflect_on_convo(persona, pending[0], pending[1])

  # Live chat: reflect once, as soon as it is (about to be) over.
  end = persona.scratch.chatting_end_time
  if (end and persona.scratch.chat
      and persona.scratch.curr_time + datetime.timedelta(0, 10) >= end
      and getattr(persona.scratch, "_reflected_chat_end", None) != end):
    persona.scratch._reflected_chat_end = end
    _reflect_on_convo(persona, persona.scratch.chatting_with,
                      persona.scratch.chat)




























