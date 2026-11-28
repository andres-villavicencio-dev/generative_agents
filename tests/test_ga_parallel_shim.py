import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipelines"))
import ga_parallel_shim as shim


def test_translate_request_moves_system_into_messages():
    req = {"model": "m", "stream": False, "think": False,
           "system": "You are a simulation assistant.",
           "messages": [{"role": "user", "content": "prompt"}],
           "options": {"num_ctx": 8192, "temperature": 0.7, "num_predict": 512}}
    out = shim.translate_request(req)
    assert out["messages"][0] == {"role": "system",
                                  "content": "You are a simulation assistant."}
    assert out["messages"][1]["content"] == "prompt"
    assert out["max_tokens"] == 512
    assert out["temperature"] == 0.7
    assert out["chat_template_kwargs"] == {"enable_thinking": False}
    assert out["top_k"] == 20 and out["top_p"] == 0.95 and out["min_p"] == 0.0


def test_translate_request_honours_think_true():
    out = shim.translate_request({"messages": [], "think": True,
                                  "options": {"num_predict": 256}})
    assert out["chat_template_kwargs"] == {"enable_thinking": True}


def test_translate_response_is_ollama_shaped():
    req = {"model": "qwen2b-ga-chat-v2-q4km:latest"}
    oai = {"choices": [{"finish_reason": "length",
                        "message": {"content": "answer",
                                    "reasoning_content": "thoughts"}}],
           "timings": {"prompt_n": 100, "prompt_ms": 10,
                       "predicted_n": 50, "predicted_ms": 250}}
    out = shim.translate_response(req, oai)
    assert out["message"]["content"] == "answer"
    assert out["message"]["thinking"] == "thoughts"
    assert out["done_reason"] == "length"
    assert out["eval_count"] == 50 and out["prompt_eval_count"] == 100
    assert out["eval_duration"] == 250000000  # ms -> ns
    assert out["total_duration"] == 260000000
    assert out["done"] is True


def test_translate_response_stop_reason():
    out = shim.translate_response(
        {"model": "m"},
        {"choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
         "timings": {}})
    assert out["done_reason"] == "stop"
    assert out["eval_count"] == 0
