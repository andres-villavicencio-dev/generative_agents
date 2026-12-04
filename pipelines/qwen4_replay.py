#!/usr/bin/env python3
"""Replay real n81 prompts against a heavy model and score them.

Usage: qwen4_replay.py [--n 2] [--callers a,b,c] [--url http://127.0.0.1:11439]
Pulls prompts (with the fast lane's recorded answer) from the n81 ledger
window and sends the exact shim-shaped request to the heavy lane.
"""
import argparse, collections, glob, json, os, statistics, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipelines"))
import ga_parallel_shim as shim  # noqa: E402

DEFAULT_CALLERS = ["run_gpt_prompt_insight_and_guidance", "run_gpt_prompt_daily_plan",
                   "run_gpt_prompt_new_decomp_schedule", "run_gpt_prompt_task_decomp",
                   "run_gpt_prompt_focal_pt", "run_gpt_prompt_create_artifact"]


def n81_window():
    d = os.path.join(ROOT, "environment/frontend_server/storage/n81/movement")
    mt = [os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".json")]
    return min(mt), max(mt) + 300


def sample(callers, n):
    lo, hi = n81_window()
    out = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "ga_traces/calls/*latest*.jsonl")):
        for line in open(f, errors="ignore"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if lo <= r.get("ts", 0) <= hi and r.get("caller") in callers and r.get("prompt"):
                if len(out[r["caller"]]) < n * 40:
                    out[r["caller"]].append(r)
    # spread the sample across the run (first, middle, last) rather than first-n
    picked = []
    for c, rows in out.items():
        rows.sort(key=lambda r: r["ts"])
        step = max(len(rows) // n, 1)
        picked += rows[::step][:n]
    return picked


def valid(caller, text):
    t = (text or "").strip()
    if not t:
        return False, "empty"
    try:
        j = json.loads(t[t.index("{"):t.rindex("}") + 1]) if "{" in t else None
    except Exception:
        j = None
    if caller == "run_gpt_prompt_insight_and_guidance":
        return (bool(j and j.get("insights") and j.get("evidence")), "json+keys" if j else "no-json")
    if caller in ("run_gpt_prompt_daily_plan", "run_gpt_prompt_new_decomp_schedule"):
        return (bool(j and len(j) >= 3), f"{len(j) if isinstance(j, (list, dict)) else 0} rows" if j is not None else "no-json")
    if caller == "run_gpt_prompt_task_decomp":
        return (("\n" in t or (j and len(j) >= 2)), "lines" if "\n" in t else ("json" if j else "single-line"))
    if caller == "run_gpt_prompt_focal_pt":
        return (len(t.split("\n")) >= 2, f"{len(t.split(chr(10)))} lines")
    if caller == "run_gpt_prompt_create_artifact":
        return (bool(j and "title" in j), "json+title" if j else "no-json")
    return True, "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="prompts per caller")
    ap.add_argument("--callers", default=",".join(DEFAULT_CALLERS))
    ap.add_argument("--url", default="http://127.0.0.1:11439")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "qwen4_replay.json"))
    a = ap.parse_args()
    rows = sample(a.callers.split(","), a.n)
    results = []
    for r in rows:
        req = {"model": shim.HEAVY_MODEL, "system": r.get("system"), "messages": [{"role": "user", "content": r["prompt"]}],
               "options": dict(r.get("options") or {}), "think": a.think}
        body = shim.translate_request(req, heavy=True)
        t0 = time.time()
        try:
            resp = shim._post(a.url + "/v1/chat/completions", body, timeout=1800)
            content = resp["choices"][0]["message"].get("content") or ""
            tim = resp.get("timings", {})
        except Exception as e:
            content, tim = "", {"error": str(e)}
        ok, why = valid(r["caller"], content)
        results.append({"caller": r["caller"], "persona": r.get("persona"), "ok": ok, "why": why,
                        "wall": round(time.time() - t0, 1),
                        "prompt_n": tim.get("prompt_n"), "gen_n": tim.get("predicted_n"),
                        "gen_tps": round(tim.get("predicted_per_second", 0), 1),
                        "fast_latency": r.get("latency_s"), "fast_prompt_n": r.get("prompt_eval_count"),
                        "fast_out": (r.get("content") or "")[:400], "heavy_out": content[:400],
                        "prompt": r["prompt"][:30000], "system": (r.get("system") or "")[:8000]})
        print(f"{r['caller'][15:]:28s} {str(r.get('persona'))[:18]:18s} ok={ok!s:5s} {why:12s} "
              f"prompt {tim.get('prompt_n')} gen {tim.get('predicted_n')} @ {tim.get('predicted_per_second', 0):.1f} tok/s "
              f"wall {results[-1]['wall']}s (fast lane {r.get('latency_s')}s)", flush=True)
    json.dump(results, open(a.out, "w"), indent=1)
    walls = [x["wall"] for x in results]
    print(f"\n{sum(x['ok'] for x in results)}/{len(results)} valid | mean wall {statistics.mean(walls):.1f}s "
          f"| mean fast-lane latency {statistics.mean(x['fast_latency'] or 0 for x in results):.2f}s | saved {a.out}")


if __name__ == "__main__":
    main()
