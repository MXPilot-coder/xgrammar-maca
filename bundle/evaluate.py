"""Evaluate the Qwen3 OpenAI-compatible endpoints independently of vLLM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "Qwen/Qwen3-0.6B"
CHAT = "/v1/chat/completions"
PROMPTS = {
    "arithmetic": ("What is 3 + 4? Reply with the result or the full equation.", (3, 4), 7),
    "chinese": ("五加六等于多少？请给出结果或完整算式。", (5, 6), 11),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def request(origin, route, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    return urlopen(Request(origin + route, data=data, headers=headers), timeout=60)


def body_for(case):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[case][0]}],
        "temperature": 0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def validate_text(case, value):
    require(isinstance(value, str), "Completion content must be text")
    _, operands, answer = PROMPTS[case]
    numbers = tuple(int(match) for match in re.findall(r"[0-9]+", value))
    valid = {(answer,), (*operands, answer), (answer, *operands, answer)}
    require(numbers in valid, f"Unexpected {case} numbers: {value!r}")


def check_models(origin):
    with request(origin, "/v1/models") as response:
        model_ids = [item["id"] for item in json.load(response)["data"]]
    require(model_ids == [MODEL], f"Unexpected advertised models: {model_ids}")
    return {"model_ids": model_ids}


def complete(origin, case):
    started = time.monotonic()
    with request(origin, CHAT, body_for(case)) as response:
        record = json.load(response)
    choice, = record["choices"]
    usage = record["usage"]
    prompt, generated, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    require(prompt > 0 and 0 < generated <= 32 and prompt + generated == total, "Invalid token accounting")
    require(record["model"] == MODEL and choice["message"]["role"] == "assistant" and choice["finish_reason"] == "stop",
            "Unexpected model, role or finish reason")
    output = choice["message"]["content"]
    validate_text(case, output)
    return {"output": output, "usage": usage, "latency_ms": round(1000 * (time.monotonic() - started), 3)}


def check_stream(origin):
    case = "chinese"
    plain = complete(origin, case)
    started = time.monotonic()
    content = []
    first_text_ms = None
    finishes = []
    done = False
    with request(origin, CHAT, {**body_for(case), "stream": True}) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Missing SSE content type")
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").lstrip()
            if data == "[DONE]":
                done = True
                break
            frame = json.loads(data)
            require(frame["model"] == MODEL, "Unexpected stream model")
            for choice in frame["choices"]:
                delta = choice["delta"].get("content")
                if delta:
                    require(not finishes, "Text arrived after stream finish")
                    if first_text_ms is None:
                        first_text_ms = round(1000 * (time.monotonic() - started), 3)
                    content.append(delta)
                if choice["finish_reason"] is not None:
                    finishes.append(choice["finish_reason"])
    output = "".join(content)
    require(done and finishes == ["stop"] and output == plain["output"], "SSE finish or greedy output differs")
    return {"output": output, "non_stream_output": plain["output"], "first_text_ms": first_text_ms, "done": done}


def check_parallel(origin):
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = {case: pool.submit(complete, origin, case) for case in PROMPTS}
        return {case: response.result() for case, response in requests.items()}


def check_invalid_model(origin):
    try:
        with request(origin, CHAT, {**body_for("arithmetic"), "model": "invalid-model"}):
            raise ValueError("Unknown model request succeeded")
    except HTTPError as error:
        with error:
            payload = json.load(error)
            detail = payload.get("error", payload)
            require(error.code == 404 and bool(detail.get("message")), "Expected structured HTTP 404")
            return {"status": error.code, "message": detail["message"]}


def check_metrics(origin):
    with request(origin, "/metrics") as response:
        lines = response.read().decode().splitlines()
    samples = [float(line.rsplit(None, 1)[-1]) for line in lines if line.startswith("vllm:generation_tokens_total{")]
    require(sum(samples) > 0, "Engine reported no generated tokens")
    return {"generated_tokens": int(sum(samples))}


def evaluate(origin):
    checks = {}
    for name, probe in {
        "models": check_models,
        "arithmetic": lambda url: complete(url, "arithmetic"),
        "chinese": lambda url: complete(url, "chinese"),
        "stream_matches": check_stream,
        "parallel_requests": check_parallel,
        "unknown_model": check_invalid_model,
        "engine_metrics": check_metrics,
    }.items():
        try:
            checks[name] = {"passed": True, **probe(origin)}
        except (ValueError, URLError, OSError, KeyError, TypeError, AttributeError) as error:
            checks[name] = {"passed": False, "error": f"{type(error).__name__}: {error}"}
    return {"schema_version": 1, "recorded_at": datetime.now(timezone.utc).isoformat(),
            "checks": checks, "passed": all(check["passed"] for check in checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18086")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(args.base_url.rstrip("/"))
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
