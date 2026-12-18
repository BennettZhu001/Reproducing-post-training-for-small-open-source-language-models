"""One OpenAI-compatible endpoint that routes judge calls and policy calls.

FoldAgent grades answers with OpenAI model names hard-coded in
envs/local_search.py (gpt-4o-mini, then gpt-4.1 for close calls) and judges
branch scope with gpt-5-nano. In eval mode it also reaches the *policy* through
the same OPENAI_BASE_URL. So this proxy, run on the GPU box, does:

  model in --judge-aliases -> --judge-upstream (e.g. mlx_lm.server on the Mac):
     1. rewrite "model" to --judge-model,
     2. ask for non-thinking output (chat_template_kwargs.enable_thinking=false),
     3. strip any <think>...</think> from the reply, so FoldAgent's
        "correct: yes/no" parser never reads the model's scratch work,
     4. log the pair to --log (JSONL) for the judge audit;
  any other model -> --policy-upstream (the vLLM server), untouched.

Only the Python standard library is used. Then set:
  OPENAI_BASE_URL=http://localhost:8100/v1   OPENAI_API_KEY=local
  OPENAI_URL=http://localhost:8100/v1/chat/completions
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
DEFAULT_ALIASES = "gpt-4o-mini,gpt-4o,gpt-4.1,gpt-4.1-mini,gpt-4.1-nano,gpt-5-nano,gpt-5-mini"


def strip_think(text: str | None) -> str | None:
    if text is None:
        return None
    text = THINK_RE.sub("", text)
    if "</think>" in text:  # opening tag was in the prompt (Qwen3 templates do this)
        text = text.split("</think>", 1)[1]
    return text.lstrip()


def rewrite_request(body: dict, served_model: str, no_think: bool = True) -> dict:
    out = dict(body)
    out["model"] = served_model
    if no_think:
        kwargs = dict(out.get("chat_template_kwargs") or {})
        kwargs["enable_thinking"] = False
        out["chat_template_kwargs"] = kwargs
    # Reasoning-model knobs some OpenAI clients send that local servers reject.
    for k in ("reasoning_effort", "verbosity", "max_completion_tokens"):
        if k in out:
            if k == "max_completion_tokens" and "max_tokens" not in out:
                out["max_tokens"] = out[k]
            out.pop(k)
    return out


def rewrite_response(resp: dict, alias: str | None) -> dict:
    out = dict(resp)
    if alias:
        out["model"] = alias
    choices = []
    for ch in out.get("choices", []):
        ch = dict(ch)
        if isinstance(ch.get("message"), dict):
            msg = dict(ch["message"])
            msg["content"] = strip_think(msg.get("content"))
            msg.pop("reasoning_content", None)
            ch["message"] = msg
        if "text" in ch:
            ch["text"] = strip_think(ch["text"])
        choices.append(ch)
    out["choices"] = choices
    return out


def _post(url: str, body: bytes, timeout: float) -> tuple[int, bytes, str]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        return r.status, r.read(), r.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), "application/json"


def make_handler(judge_upstream: str, judge_model: str, aliases: set[str], policy_upstream: str | None,
                 no_think: bool, log_path: str | None, timeout: float):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_bytes(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send(self, code: int, obj: dict):
            self._send_bytes(code, json.dumps(obj).encode())

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                data = [{"id": a, "object": "model"} for a in sorted(aliases)]
                if policy_upstream:
                    try:
                        r = urllib.request.urlopen(policy_upstream.rstrip("/") + "/models", timeout=10)
                        data += json.loads(r.read()).get("data", [])
                    except (urllib.error.URLError, TimeoutError, ValueError):
                        pass
                return self._send(200, {"object": "list", "data": data})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.rstrip("/")
            if not path.endswith("completions"):
                return self._send(404, {"error": "only /completions and /chat/completions are proxied"})
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                req = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "bad json"})
            alias = req.get("model")
            suffix = "/chat/completions" if path.endswith("chat/completions") else "/completions"
            if alias not in aliases:
                if not policy_upstream:
                    return self._send(404, {"error": f"model {alias!r} is not a judge alias and no policy upstream is set"})
                try:  # policy: forward untouched (a streamed reply arrives as one buffered body)
                    code, body, ctype = _post(policy_upstream.rstrip("/") + suffix, raw, timeout)
                except (urllib.error.URLError, TimeoutError) as e:
                    return self._send(502, {"error": f"policy upstream unreachable: {e}"})
                return self._send_bytes(code, body, ctype)
            if req.get("stream"):
                return self._send(400, {"error": "streaming judge calls are not supported"})
            t0 = time.time()
            fwd = rewrite_request(req, judge_model, no_think)
            try:
                code, body, _ = _post(judge_upstream.rstrip("/") + suffix, json.dumps(fwd).encode(), timeout)
            except (urllib.error.URLError, TimeoutError) as e:
                return self._send(502, {"error": f"judge upstream unreachable: {e}"})
            if code != 200:
                return self._send_bytes(code, body)
            out = rewrite_response(json.loads(body), alias)
            if log_path:
                rec = {"t": t0, "alias": alias, "latency_s": round(time.time() - t0, 3),
                       "messages": req.get("messages"),
                       "reply": [c.get("message", {}).get("content") for c in out.get("choices", [])]}
                with lock, open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
            self._send(200, out)

    return Handler


def serve(judge_upstream: str, judge_model: str, aliases: str = DEFAULT_ALIASES, policy_upstream: str | None = None,
          host="0.0.0.0", port=8100, no_think=True, log_path=None, timeout=300.0) -> ThreadingHTTPServer:
    alias_set = {a.strip() for a in aliases.split(",") if a.strip()}
    handler = make_handler(judge_upstream, judge_model, alias_set, policy_upstream, no_think, log_path, timeout)
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judge-upstream", required=True, help="OpenAI-compatible base URL of the judge, e.g. http://mac:8080/v1")
    ap.add_argument("--judge-model", required=True, help="model name the judge server expects")
    ap.add_argument("--judge-aliases", default=DEFAULT_ALIASES, help="comma-separated model names to treat as judge calls")
    ap.add_argument("--policy-upstream", help="base URL of the policy vLLM server (eval mode)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--allow-thinking", action="store_true")
    ap.add_argument("--log", help="JSONL file for every judged request (judge audit)")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args(argv)
    srv = serve(args.judge_upstream, args.judge_model, args.judge_aliases, args.policy_upstream, args.host,
                args.port, not args.allow_thinking, args.log, args.timeout)
    print(f"router on {args.host}:{args.port}: judge aliases -> {args.judge_upstream} ({args.judge_model}); "
          f"other models -> {args.policy_upstream or 'rejected'}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
