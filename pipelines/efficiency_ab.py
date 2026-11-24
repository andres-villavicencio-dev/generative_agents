#!/usr/bin/env python3
"""Reproducible A/B for the Nov 2026 efficiency levers (run n77 corpus).

Modes:
  insight  - replay real insight prompts asking for 5 vs 3 insights; checks
             the SFT model obeys the count and keeps evidence format valid.
  quant    - Q8_0 vs Q4_K_M on a mixed prompt corpus: decode tok/s, output
             similarity vs a Q8-vs-Q8 noise floor, format compliance.

Usage: efficiency_ab.py {insight|quant} [n_prompts=24]
Env: GA_OLLAMA_URL (default http://127.0.0.1:11436), Q4_MODEL, Q8_MODEL.
"""
import ast, collections, datetime, difflib, glob, json, os, random, re, statistics, sys, time, urllib.request

REPO = "/home/andus/Projects/generative_agents"
LO = datetime.datetime(2026, 11, 22, 0, 4).timestamp()
HI = datetime.datetime(2026, 11, 22, 2, 47).timestamp()
URL = os.environ.get("GA_OLLAMA_URL", "http://127.0.0.1:11436") + "/api/chat"
Q8 = os.environ.get("Q8_MODEL", "qwen2b-ga-chat-v2:latest")
Q4 = os.environ.get("Q4_MODEL", "qwen2b-ga-chat-v2-q4km:latest")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
rng = random.Random(7)


def calls():
  out = collections.defaultdict(list)
  for f in glob.glob(f"{REPO}/ga_traces/calls/*.jsonl"):
    for l in open(f, errors="ignore"):
      try:
        r = json.loads(l)
        ts = float(r.get("ts") or 0)
      except Exception:
        continue
      if LO <= ts <= HI and (r.get("eval_count") or 0) > 40:
        out[r.get("caller")].append(r)
  return out


def ask(rec, model, prompt=None):
  try:
    opts = ast.literal_eval(rec.get("options") or "{}")
  except Exception:
    opts = {}
  options = {"num_ctx": opts.get("num_ctx", 8192),
             "temperature": opts.get("temperature", 0.7),
             "num_predict": opts.get("num_predict", 512)}
  body = {"model": model, "stream": False, "think": False,
          "messages": [{"role": "system", "content": rec.get("system") or ""},
                        {"role": "user", "content": prompt or rec["prompt"]}],
          "options": options}
  r = json.load(urllib.request.urlopen(urllib.request.Request(
      URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=300))
  d = r.get("eval_duration", 0) / 1e9
  return {"text": r.get("message", {}).get("content", ""),
          "tok": r.get("eval_count", 0), "tps": r.get("eval_count", 0) / d if d else 0,
          "done": r.get("done_reason")}


def insight():
  pool = calls().get("run_gpt_prompt_insight_and_guidance", [])
  sample = rng.sample(pool, min(N, len(pool)))
  res = {5: [], 3: []}
  for r in sample:
    p3 = re.sub(r"What 5 high-level insights", "What 3 high-level insights", r["prompt"])
    for n, p in ((5, r["prompt"]), (3, p3)):
      o = ask(r, Q8, p)
      lines = [l for l in o["text"].split("\n") if "(because of" in l]
      valid = all(re.search(r"\(because of [\d, ]+\)", l) for l in lines)
      res[n].append({"lines": len(lines), "tok": o["tok"], "valid": valid})
  for n in (5, 3):
    a = res[n]
    print(f"n={n}: lines {statistics.mean(x['lines'] for x in a):.1f} | "
          f"out tok {statistics.mean(x['tok'] for x in a):.0f} | "
          f"valid-format {sum(x['valid'] for x in a)}/{len(a)}")
  print(f"token cut {(1 - statistics.mean(x['tok'] for x in res[3]) / statistics.mean(x['tok'] for x in res[5])) * 100:.0f}%")


def fmt(caller, text):
  s = (text or "").lstrip().lower()
  if caller == "generate_one_utterance":
    return s.startswith("utterance")
  if caller == "run_gpt_prompt_insight_and_guidance":
    return "(because of" in (text or "")
  return bool(re.search(r"\d\)", text or ""))


def quant():
  by = calls()
  sample = []
  for caller, k in (("generate_one_utterance", N // 2),
                    ("run_gpt_prompt_insight_and_guidance", N // 4),
                    ("run_gpt_prompt_new_decomp_schedule", N // 8),
                    ("run_gpt_prompt_task_decomp", N // 8)):
    sample += [(caller, r) for r in rng.sample(by.get(caller, []), min(k, len(by.get(caller, []))))]
  rows = []
  for caller, r in sample:
    a, b, q = ask(r, Q8), ask(r, Q8), ask(r, Q4)
    rows.append((caller, a, b, q))
  ctl = statistics.mean(difflib.SequenceMatcher(None, a["text"], b["text"]).ratio() for _, a, b, _ in rows)
  cmp = statistics.mean(difflib.SequenceMatcher(None, a["text"], q["text"]).ratio() for _, a, _, q in rows)
  t8 = statistics.mean(a["tps"] for _, a, _, _ in rows)
  t4 = statistics.mean(q["tps"] for _, _, _, q in rows)
  print(f"decode: Q8 {t8:.1f} tok/s | Q4 {t4:.1f} tok/s = {t4/t8:.2f}x")
  print(f"Q8-vs-Q8 noise floor {ctl:.3f} | Q4-vs-Q8 {cmp:.3f}")
  print(f"format: Q8 {sum(fmt(c,a['text']) for c,a,_,_ in rows)}/{len(rows)} | "
        f"Q4 {sum(fmt(c,q['text']) for c,_,_,q in rows)}/{len(rows)}")
  print(f"empty Q4: {sum(not q['text'].strip() for _,_,_,q in rows)}")


if __name__ == "__main__":
  {"insight": insight, "quant": quant}[sys.argv[1] if len(sys.argv) > 1 else "insight"]()
