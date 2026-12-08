"""Stage 6: serve the fused model with mlx_lm.server and send it one real request.

Usage:
  uv run python scripts/serve_check.py --model models/qwen3-1.7b-text2sql
Starts the server, asks the first test question through the OpenAI-compatible chat endpoint,
scores the reply by execution and writes results/serve_example.json.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from text2sql.metrics import score_prediction
from text2sql.prompt import build_prompt, extract_sql

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_ARGS = '{"enable_thinking": false}'


def free_port() -> int:
    # Another server already on the port would answer for the wrong model.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(url: str, server: subprocess.Popen, timeout_s: float = 180) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("mlx_lm.server exited before answering")
        try:
            return json.loads(urllib.request.urlopen(url, timeout=2).read())
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"server did not answer at {url}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "models" / "qwen3-1.7b-text2sql"))
    p.add_argument("--port", type=int, default=None, help="Defaults to a free port.")
    p.add_argument("--results", default=str(ROOT / "results" / "serve_example.json"))
    args = p.parse_args()

    args.port = args.port or free_port()
    example = json.loads((ROOT / "data" / "test.jsonl").read_text().splitlines()[0])
    cmd = [sys.executable, "-m", "mlx_lm", "server", "--model", args.model,
           "--port", str(args.port), "--chat-template-args", TEMPLATE_ARGS]
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{args.port}"
        wait_for(f"{base}/v1/models", server)
        body = {
            "messages": [{"role": "user",
                          "content": build_prompt(example["context"], example["question"])}],
            "max_tokens": 256,
            "temperature": 0.0,
        }
        req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        reply = json.loads(urllib.request.urlopen(req, timeout=120).read())
        seconds = time.perf_counter() - t0
    finally:
        server.terminate()
        server.wait(timeout=30)

    text = reply["choices"][0]["message"]["content"]
    sql = extract_sql(text)
    score = score_prediction(example["context"], example["sql"], sql, example["ordered"])
    summary = {
        "serve_command": " ".join(["uv run mlx_lm.server", "--model",
                                   str(Path(args.model).resolve().relative_to(ROOT)), "--port",
                                   "8080", "--chat-template-args", f"'{TEMPLATE_ARGS}'"]),
        "question": example["question"],
        "reply": text,
        "reference_sql": example["sql"],
        "executes": score.valid,
        "same_result_as_reference": score.correct,
        "request_seconds": round(seconds, 2),
        "completion_tokens": reply.get("usage", {}).get("completion_tokens"),
    }
    Path(args.results).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
