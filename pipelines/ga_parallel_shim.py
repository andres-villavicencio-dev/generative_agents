#!/usr/bin/env python3
"""Ollama-compatible shim in front of a standalone llama.cpp runner.

Why: ollama 0.35 clamps qwen35 (hybrid linear-attention) models to -np 1 in
server/sched.go -- "model architecture does not currently support parallel
requests". llama.cpp itself handles 8 slots on the same fine-tuned GGUF just
fine (validated: 2.06x wall on 8 concurrent GA prompts, 8/8 format-valid,
no cross-slot corruption). The GA sim speaks ollama's /api/chat and
/api/embeddings, so this shim translates:

  POST /api/chat       -> llama.cpp /v1/chat/completions (ollama-shaped reply)
  POST /api/embeddings -> passthrough to ollama (embedder stays on :11436)
  everything else      -> passthrough to ollama

Env: GA_SHIM_PORT, GA_LLAMA_URL, GA_OLLAMA_URL (CLI args override).
Rollback: point GA_OLLAMA_URL back at ollama (:11436); nothing else changes.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLAMA = os.environ.get("GA_LLAMA_URL", "http://127.0.0.1:11437")
OLLAMA = os.environ.get("GA_OLLAMA_URL", "http://127.0.0.1:11436")


def _post(url, body, timeout=300):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _proxy(url, raw, timeout=300):
    req = urllib.request.Request(
        url, data=raw, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.status


def translate_request(req):
    """ollama /api/chat body -> llama.cpp /v1/chat/completions body."""
    opts = req.get("options") or {}
    messages = []
    if req.get("system"):
        messages.append({"role": "system", "content": req["system"]})
    for m in req.get("messages", []):
        messages.append({"role": m.get("role", "user"),
                         "content": m.get("content", "")})
    body = {
        "messages": messages,
        "stream": False,
        # Match the ollama Modelfile's sampling for qwen2b-ga-chat-v2-q4km:
        # temperature 0.7, top_k 20, top_p 0.95, no min_p floor.
        "temperature": opts.get("temperature", 0.7),
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "max_tokens": int(opts.get("num_predict", 512)),
        # think=false must suppress the template's <think> block; llama.cpp's
        # jinja template reads enable_thinking (verified present in the GGUF).
        "chat_template_kwargs": {"enable_thinking": bool(req.get("think", False))},
    }
    return body


def translate_response(req, oai):
    """llama.cpp OpenAI reply -> ollama /api/chat reply (trace-compatible)."""
    choice = (oai.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    t = oai.get("timings") or {}
    prompt_ms = t.get("prompt_ms", 0)
    pred_ms = t.get("predicted_ms", 0)
    return {
        "model": req.get("model", ""),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "message": {
            "role": "assistant",
            "content": text,
            "thinking": reasoning,
        },
        "done": True,
        "done_reason": "length" if choice.get("finish_reason") == "length" else "stop",
        # ollama durations are nanoseconds; llama.cpp reports milliseconds.
        "total_duration": int((prompt_ms + pred_ms) * 1e6),
        "load_duration": 0,
        "prompt_eval_count": t.get("prompt_n", 0),
        "prompt_eval_duration": int(prompt_ms * 1e6),
        "eval_count": t.get("predicted_n", 0),
        "eval_duration": int(pred_ms * 1e6),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Keep the journal clean; one line per request at INFO would be noisy.
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read(self):
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send({"status": "ok", "backend": "llama.cpp-parallel"})
        try:
            with urllib.request.urlopen(OLLAMA + self.path, timeout=30) as r:
                raw, code = r.read(), r.status
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as e:
            self._send({"error": str(e)}, 502)

    def do_POST(self):
        raw = self._read()
        try:
            req = json.loads(raw)
        except Exception:
            return self._send({"error": "invalid JSON body"}, 400)
        if self.path.startswith("/api/chat"):
            try:
                oai = _post(LLAMA + "/v1/chat/completions", translate_request(req))
                return self._send(translate_response(req, oai))
            except urllib.error.HTTPError as e:
                return self._send({"error": e.read().decode("utf-8", "replace")}, e.code)
            except Exception as e:
                return self._send({"error": str(e)}, 502)
        # Embeddings, tags, ps, version: ollama handles them.
        try:
            out, code = _proxy(OLLAMA + self.path, raw)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
        except urllib.error.HTTPError as e:
            self._send({"error": e.read().decode("utf-8", "replace")}, e.code)
        except Exception as e:
            self._send({"error": str(e)}, 502)


def main():
    global LLAMA, OLLAMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("GA_SHIM_PORT", "11438")))
    ap.add_argument("--llama", default=LLAMA)
    ap.add_argument("--ollama", default=OLLAMA)
    a = ap.parse_args()
    LLAMA, OLLAMA = a.llama, a.ollama
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[ga-shim] :{a.port} -> llama {LLAMA} | ollama {OLLAMA}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
