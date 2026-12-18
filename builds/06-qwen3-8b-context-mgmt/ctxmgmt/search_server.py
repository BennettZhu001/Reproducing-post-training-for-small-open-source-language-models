"""BrowseComp-Plus retrieval server that runs on CUDA, Apple MPS or CPU.

It speaks the same HTTP API as FoldAgent's envs/search_server.py, so
FoldAgent's LocalSearch client works unchanged (set LOCAL_SEARCH_URL):

  POST /search {"query": str, "k": int}        -> {"results": [{docid, url, text, score}], "took_ms"}
  POST /open   {"docid": str?, "url": str?}    -> {"results": [{docid, url, text}], "took_ms"}
  GET  /health                                 -> {"ok": true, "docs": N}

Why our own: FoldAgent's server is CUDA-only. In Week 4 both 5090s train and
the 4090 runs the continual pilot, so the retriever moves to the Mac Studio
(Qwen3-Embedding-8B on MPS, 100K x 4096 matrix in unified memory).

Design: request threads put (query, k, slot) on a queue; one encoder thread
drains up to --max-batch queries (or waits --batch-wait-ms), embeds them in one
forward pass, scores against the corpus matrix and wakes each request. This is
the same micro-batching idea as vLLM's continuous batching, in 40 lines.

Corpus embeddings: either FoldAgent's precomputed `corpus_embeddings.pkl`
(dict with "embeddings" and "docids", from the HF dataset miaolu3/browsecomp-plus;
pickle runs code on load, so only load a file you trust) or a .npy matrix +
docids JSON that `--build` writes from the corpus with the same encoder.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Sequence

import numpy as np

QUERY_TASK = "Given a web search query, retrieve relevant passages that answer the query"
TRUNC_MARK = "\n[Document is truncated.]"


def query_prompt(task: str = QUERY_TASK) -> str:
    """Qwen3-Embedding instruction format for queries (documents get no instruction)."""
    return f"Instruct: {task}\nQuery:"


def first_words(text: str, n: int) -> str:
    words = text.split()
    if len(words) <= n:
        return text
    return " ".join(words[:n]) + TRUNC_MARK


@dataclass
class Corpus:
    docids: list[str]
    texts: list[str]
    urls: list[str]
    matrix: np.ndarray  # [n_docs, dim], float32
    by_docid: dict[str, int] = field(default_factory=dict)
    by_url: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if self.matrix.shape[0] != len(self.docids):
            raise ValueError(f"{self.matrix.shape[0]} embeddings for {len(self.docids)} docs")
        self.by_docid = {d: i for i, d in enumerate(self.docids)}
        self.by_url = {u: i for i, u in enumerate(self.urls) if u}

    def search(self, qvecs: np.ndarray, k: int) -> list[list[tuple[int, float]]]:
        scores = qvecs @ self.matrix.T  # [n_queries, n_docs]
        k = min(k, scores.shape[1])
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        out = []
        for row, idx in zip(scores, top):
            order = idx[np.argsort(-row[idx])]
            out.append([(int(i), float(row[i])) for i in order])
        return out


class Batcher:
    """Collects queries from many HTTP threads and encodes them together."""

    def __init__(self, encode: Callable[[Sequence[str]], np.ndarray], corpus: Corpus,
                 max_batch: int = 64, wait_ms: float = 5.0):
        self.encode, self.corpus = encode, corpus
        self.max_batch, self.wait = max_batch, wait_ms / 1000
        self.q: queue.Queue = queue.Queue()
        self.n_batches = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, query: str, k: int, timeout: float = 60.0) -> list[tuple[int, float]]:
        slot = {"done": threading.Event()}
        self.q.put((query, k, slot))
        if not slot["done"].wait(timeout):
            raise TimeoutError("search timed out")
        if "error" in slot:
            raise RuntimeError(slot["error"])
        return slot["hits"]

    def _loop(self):
        while True:
            batch = [self.q.get()]
            deadline = time.monotonic() + self.wait
            while len(batch) < self.max_batch:
                rest = deadline - time.monotonic()
                if rest <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=rest))
                except queue.Empty:
                    break
            try:
                vecs = np.asarray(self.encode([b[0] for b in batch]), dtype=np.float32)
                hits = self.corpus.search(vecs, max(b[1] for b in batch))
                for (_, k, slot), h in zip(batch, hits):
                    slot["hits"] = h[:k]
            except Exception as e:  # report to every waiting request
                for _, _, slot in batch:
                    slot["error"] = repr(e)
            self.n_batches += 1
            for _, _, slot in batch:
                slot["done"].set()


def make_handler(corpus: Corpus, batcher: Batcher, search_words: int = 1000, open_words: int = 15000):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._send(200, {"ok": True, "docs": len(corpus.docids), "batches": batcher.n_batches})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            t0 = time.perf_counter()
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "bad json"})
            path = self.path.rstrip("/")
            if path == "/search":
                query = str(req.get("query", "")).strip()
                if not query:
                    return self._send(400, {"error": "empty query"})
                try:
                    hits = batcher.submit(query, int(req.get("k", 20)))
                except TimeoutError:
                    return self._send(408, {"error": "timeout"})
                except RuntimeError as e:
                    return self._send(500, {"error": str(e)})
                results = [{"docid": corpus.docids[i], "url": corpus.urls[i],
                            "text": first_words(corpus.texts[i], search_words), "score": s} for i, s in hits]
            elif path == "/open":
                i = corpus.by_docid.get(str(req.get("docid"))) if req.get("docid") is not None else None
                if i is None and req.get("url"):
                    i = corpus.by_url.get(req["url"])
                if i is None:
                    results = [{"docid": req.get("docid"), "url": req.get("url") or "ERROR",
                                "text": "Fetch document error: unknown docid or url."}]
                else:
                    results = [{"docid": corpus.docids[i], "url": corpus.urls[i],
                                "text": first_words(corpus.texts[i], open_words)}]
            else:
                return self._send(404, {"error": "not found"})
            self._send(200, {"results": results, "took_ms": round(1000 * (time.perf_counter() - t0), 1)})

    return Handler


def serve(corpus: Corpus, encode, host: str = "0.0.0.0", port: int = 8000, max_batch: int = 64,
          wait_ms: float = 5.0) -> ThreadingHTTPServer:
    batcher = Batcher(encode, corpus, max_batch, wait_ms)
    srv = ThreadingHTTPServer((host, port), make_handler(corpus, batcher))
    srv.daemon_threads = True
    return srv


# ---------------------------------------------------------------- loading


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(model: str, device: str, task: str = QUERY_TASK):
    import torch
    from sentence_transformers import SentenceTransformer

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    st = SentenceTransformer(model, device=device, model_kwargs={"torch_dtype": dtype})
    prompt = query_prompt(task)

    def encode(texts: Sequence[str]) -> np.ndarray:
        with torch.inference_mode():
            v = st.encode(list(texts), prompt=prompt, normalize_embeddings=True, convert_to_numpy=True)
        return v.astype(np.float32)

    return st, encode


def load_corpus(corpus_name: str, emb_pkl: str | None, emb_npy: str | None, docids_json: str | None,
                normalize: bool = False) -> Corpus:
    from datasets import load_dataset

    ds = load_dataset(corpus_name, split="train")
    rec = {str(r["docid"]): (r.get("text") or "", r.get("url") or "") for r in ds}
    if emb_npy:
        mat = np.load(emb_npy, mmap_mode=None).astype(np.float32)
        ids = [str(x) for x in json.loads(open(docids_json).read())]
    else:
        import pickle  # noqa: S403 - trusted file only (see module docstring)

        with open(emb_pkl, "rb") as f:
            obj = pickle.load(f)  # noqa: S301
        emb = obj["embeddings"]
        mat = (emb.float().cpu().numpy() if hasattr(emb, "cpu") else np.asarray(emb)).astype(np.float32)
        ids = [str(x) for x in obj["docids"]]
    norms = np.linalg.norm(mat, axis=1)
    print(f"corpus embeddings {mat.shape}, row norm mean {norms.mean():.3f} (min {norms.min():.3f})", flush=True)
    if normalize:
        mat /= np.maximum(norms[:, None], 1e-12)
    missing = [d for d in ids if d not in rec]
    if missing:
        print(f"warning: {len(missing)} embedded docids are not in the corpus", flush=True)
    return Corpus(ids, [rec.get(d, ("", ""))[0] for d in ids], [rec.get(d, ("", ""))[1] for d in ids], mat)


def build_embeddings(corpus_name: str, model: str, device: str, out_npy: str, out_ids: str,
                     max_doc_tokens: int = 512, batch: int = 16) -> None:
    """Encode every document (no instruction prefix) and save a float16 matrix."""
    from datasets import load_dataset

    st, _ = load_encoder(model, device)
    st.max_seq_length = max_doc_tokens
    ds = load_dataset(corpus_name, split="train")
    ids = [str(x) for x in ds["docid"]]
    vecs = st.encode(ds["text"], batch_size=batch, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=True)
    np.save(out_npy, vecs.astype(np.float16))
    with open(out_ids, "w") as f:
        json.dump(ids, f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--corpus", default="Tevatron/browsecomp-plus-corpus")
    ap.add_argument("--embeddings-pkl", help="FoldAgent corpus_embeddings.pkl (trusted source only)")
    ap.add_argument("--embeddings-npy", help="matrix written by --build")
    ap.add_argument("--docids-json", help="docid list written by --build")
    ap.add_argument("--normalize-corpus", action="store_true", help="L2-normalize corpus rows (FoldAgent does not)")
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--batch-wait-ms", type=float, default=5.0)
    ap.add_argument("--build", action="store_true", help="encode the corpus to --embeddings-npy and exit")
    ap.add_argument("--max-doc-tokens", type=int, default=512)
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    if args.build:
        if not (args.embeddings_npy and args.docids_json):
            raise SystemExit("--build needs --embeddings-npy and --docids-json")
        build_embeddings(args.corpus, args.model, device, args.embeddings_npy, args.docids_json, args.max_doc_tokens)
        return
    if not (args.embeddings_pkl or (args.embeddings_npy and args.docids_json)):
        raise SystemExit("give --embeddings-pkl or --embeddings-npy with --docids-json")
    corpus = load_corpus(args.corpus, args.embeddings_pkl, args.embeddings_npy, args.docids_json,
                         args.normalize_corpus)
    _, encode = load_encoder(args.model, device)
    srv = serve(corpus, encode, args.host, args.port, args.max_batch, args.batch_wait_ms)
    print(f"search server on {args.host}:{args.port} ({device}, {len(corpus.docids)} docs)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
