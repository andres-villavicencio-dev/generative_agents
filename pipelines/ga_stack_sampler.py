#!/usr/bin/env python3
"""In-process wall-clock stack sampler for the GA backend (no ptrace needed).

Activated by GA_STACK_SAMPLE=1 — imported through a sitecustomize shim on
PYTHONPATH so the sim code itself is untouched. A daemon thread snapshots every
other thread's Python stack GA_STACK_RATE times per second and counts the
innermost GA_STACK_DEPTH frames per thread class. ALL threads are sampled
whether running or blocked, so the counts are wall-clock shares: a stack that
ends in a lock acquire or a socket recv is time spent WAITING there.

Every GA_STACK_FLUSH seconds the aggregate is rewritten to
$GA_STACK_OUT/<tag>_<pid>.json.
"""
import json
import os
import sys
import threading
import time

_RATE = float(os.environ.get("GA_STACK_RATE", "20"))      # samples per second
_FLUSH = float(os.environ.get("GA_STACK_FLUSH", "30"))    # seconds
_OUT = os.environ.get("GA_STACK_OUT", "/tmp/ga_stacks")
_DEPTH = int(os.environ.get("GA_STACK_DEPTH", "4"))       # innermost frames kept


def _tag():
    blob = " ".join(sys.argv) + " " + os.environ.get("GA_STACK_TAG", "")
    for name in ("reverie", "headless_driver", "run_live3d_resume"):
        if name in blob:
            return name
    return "python"


def _stack_key(frame):
    parts = []
    f = frame
    while f is not None and len(parts) < _DEPTH:
        co = f.f_code
        parts.append(f"{co.co_name}@{os.path.basename(co.co_filename)}:{f.f_lineno}")
        f = f.f_back
    return " <- ".join(parts)


def _class(name):
    if name.startswith("chat:"):
        return "chat:*"
    if name.startswith("ThreadPoolExecutor"):
        return "pool:*"
    return name


def start():
    if any(t.name == "stack-sampler" for t in threading.enumerate()):
        return
    os.makedirs(_OUT, exist_ok=True)
    path = os.path.join(_OUT, f"{_tag()}_{os.getpid()}.json")
    state = {"ticks": 0, "counts": {}, "threads": {}}
    main_ident = threading.main_thread().ident
    t0 = time.time()

    def loop():
        period = 1.0 / _RATE
        last_flush = time.time()
        me = threading.get_ident()   # the sampler thread itself — skip only our own frames
        while True:
            nxt = time.time() + period
            frames = sys._current_frames()
            names = {t.ident: t.name for t in threading.enumerate()}
            names[main_ident] = "MainThread"
            state["ticks"] += 1
            counts, threads = state["counts"], state["threads"]
            for tid, frame in frames.items():
                if tid == me:
                    continue
                name = _class(names.get(tid, f"t{tid}"))
                threads[name] = threads.get(name, 0) + 1
                key = name + " | " + _stack_key(frame)
                counts[key] = counts.get(key, 0) + 1
            now = time.time()
            if now - last_flush >= _FLUSH:
                last_flush = now
                try:
                    state["elapsed_s"] = round(now - t0, 1)
                    state["rate"] = _RATE
                    state["argv"] = sys.argv[:6]
                    tmp = path + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump(state, f)
                    os.replace(tmp, path)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(max(0.0, nxt - time.time()))

    threading.Thread(target=loop, name="stack-sampler", daemon=True).start()
    print(f"[stack-sampler] on: {path} rate={_RATE}/s depth={_DEPTH}", flush=True)


if os.environ.get("GA_STACK_SAMPLE") == "1":
    try:
        start()
    except Exception as exc:  # noqa: BLE001
        print(f"[stack-sampler] failed to start: {exc}", flush=True)
