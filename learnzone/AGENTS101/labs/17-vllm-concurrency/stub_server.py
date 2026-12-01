# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""A fake streaming server for rehearsing `lab.py --live` without a GPU. Not vLLM, not a model.

    uv run stub_server.py --port 8077
    uv run lab.py --live --base-url http://127.0.0.1:8077/v1 --model stub --input-len 50 --output-len 20

It streams OpenAI-style chat completion chunks ("data: {...}" lines, then "data: [DONE]")
and serves a /metrics page using the vLLM metric names from brief 17. Only `--slots`
requests run at once (a stand-in for the KV-cache ceiling); the rest wait. Every delay
is an arbitrary constant: its numbers say nothing about vLLM or the L4.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"running": 0, "waiting": 0}
LOCK = threading.Lock()


def make_handler(slots: threading.Semaphore, n_slots: int, prefill_ms_per_100: float,
                 token_ms: float, token_ms_per_running: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # stream until the connection closes

        def log_message(self, *args):  # keep the terminal quiet
            pass

        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404)
                return
            with LOCK:
                running, waiting = STATE["running"], STATE["waiting"]
            body = "\n".join([
                "# stub metrics, names from brief 17; format is this stub's own",
                f'vllm:num_requests_running{{model_name="stub"}} {running}',
                f'vllm:num_requests_waiting{{model_name="stub"}} {waiting}',
                f'vllm:kv_cache_usage_perc{{model_name="stub"}} {running / n_slots:.3f}',
                'vllm:num_preemptions_total{model_name="stub"} 0',
                'vllm:prefix_cache_hits_total{model_name="stub"} 0',
                'vllm:prefix_cache_queries_total{model_name="stub"} 0',
            ]) + "\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body.encode())

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            prompt_words = sum(len(m.get("content", "").split()) for m in request.get("messages", []))
            max_tokens = int(request.get("max_tokens") or 16)
            with LOCK:
                STATE["waiting"] += 1
            slots.acquire()
            with LOCK:
                STATE["waiting"] -= 1
                STATE["running"] += 1
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(prefill_ms_per_100 * prompt_words / 100 / 1000)  # fake prefill
                for i in range(max_tokens):
                    if i:
                        with LOCK:
                            running = STATE["running"]
                        time.sleep((token_ms + token_ms_per_running * running) / 1000)  # fake decode step
                    chunk = {"choices": [{"index": 0, "delta": {"content": f"tok{i} "}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                usage = {"choices": [], "usage": {"prompt_tokens": prompt_words, "completion_tokens": max_tokens}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            finally:
                with LOCK:
                    STATE["running"] -= 1
                slots.release()

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="Fake streaming chat-completions server (no model, no GPU).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8077)
    p.add_argument("--slots", type=int, default=16, help="requests that run at once; the rest wait")
    p.add_argument("--prefill-ms-per-100", type=float, default=2.0, help="fake prefill time per 100 prompt words")
    p.add_argument("--token-ms", type=float, default=4.0, help="fake decode step at batch 1")
    p.add_argument("--token-ms-per-running", type=float, default=0.25, help="extra step time per running request")
    args = p.parse_args()
    handler = make_handler(threading.Semaphore(args.slots), args.slots, args.prefill_ms_per_100,
                           args.token_ms, args.token_ms_per_running)
    ThreadingHTTPServer.request_queue_size = 128  # accept a burst of 64 connections
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    print(f"stub listening on http://{args.host}:{args.port}/v1 (slots={args.slots}); Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
