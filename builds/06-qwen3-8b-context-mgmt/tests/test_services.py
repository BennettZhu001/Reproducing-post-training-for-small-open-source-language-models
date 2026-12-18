import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from ctxmgmt import judge_proxy, search_server


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def start(srv):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def test_search_server_batches_and_matches_foldagent_api():
    docs = ["alpha " * 2000, "beta gamma", "gamma delta"]
    mat = np.eye(3, 4, dtype=np.float32)  # doc i points along axis i
    corpus = search_server.Corpus(["d0", "d1", "d2"], docs, ["u0", "u1", "u2"], mat)
    calls = []

    def encode(qs):
        calls.append(len(qs))
        return np.stack([np.eye(4, dtype=np.float32)[int(q[-1])] for q in qs])

    srv = search_server.serve(corpus, encode, "127.0.0.1", 0, max_batch=8, wait_ms=50)
    url = start(srv)
    out = [None] * 6
    threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, post(url + "/search", {"query": f"q{i % 3}", "k": 2})))
               for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(o["results"][0]["docid"] == f"d{i % 3}" for i, o in enumerate(out))
    assert sum(calls) == 6 and max(calls) > 1  # concurrent queries were encoded together
    r0 = out[0]["results"][0]
    assert set(r0) == {"docid", "url", "text", "score"} and r0["text"].endswith("[Document is truncated.]")
    opened = post(url + "/open", {"url": "u1"})["results"][0]
    assert opened["docid"] == "d1" and opened["text"] == "beta gamma"
    assert "error" in post(url + "/open", {"docid": "nope"})["results"][0]["text"]
    srv.shutdown()


class FakeUpstream(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeUpstream.seen.append(body)
        content = "<think>correct: yes ... wait</think>\ncorrect: no" if "judge" in body["model"] else "policy reply"
        out = json.dumps({"model": body["model"], "choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def test_router_rewrites_judge_calls_and_passes_policy_calls(tmp_path):
    up = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    up_url = start(up) + "/v1"
    log = tmp_path / "judge.jsonl"
    srv = judge_proxy.serve(up_url, "local-judge", policy_upstream=up_url, host="127.0.0.1", port=0, log_path=str(log))
    url = start(srv) + "/v1/chat/completions"
    r = post(url, {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 9})
    assert r["model"] == "gpt-4o-mini"
    assert r["choices"][0]["message"]["content"] == "correct: no"  # the scratch-work "yes" is gone
    sent = FakeUpstream.seen[-1]
    assert sent["model"] == "local-judge" and sent["chat_template_kwargs"]["enable_thinking"] is False
    assert sent["max_tokens"] == 9 and "max_completion_tokens" not in sent
    r = post(url, {"model": "qwen3-8b", "messages": [{"role": "user", "content": "x"}]})
    assert r["choices"][0]["message"]["content"] == "policy reply" and FakeUpstream.seen[-1]["model"] == "qwen3-8b"
    assert len(log.read_text().splitlines()) == 1
    srv.shutdown()
    up.shutdown()


def test_strip_think_handles_prompt_opened_blocks():
    assert judge_proxy.strip_think("reasoning</think>\n\nfinal") == "final"
    assert judge_proxy.strip_think("plain") == "plain"
