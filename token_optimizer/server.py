#!/usr/bin/env python3
"""server.py — the merge point between the web console and the harness.

One process serves BOTH the built frontend and the engine, so they share an
origin (no CORS) and the page calls the same Python code the CLI uses:

    GET  /                served from frontend/dist/ (built by `npm run build`)
    GET  /api/health      is the engine up? are embeddings available?
    POST /api/trim        run the REAL trimmer (real tokenizer + chosen relevance)
    POST /api/dedup       run the REAL deduplicator (drop near-duplicate sentences)
    POST /api/rag         run the REAL token-aware RAG packer (chunk budget packing)
    POST /api/distill     run the REAL heuristic prompt distiller
    POST /api/cache_check run the REAL cache similarity check (hit/miss + score)
    POST /api/compress    run the REAL conversation-history compressor
    GET  /api/results     latest results/*.json — sweeps, benchmarks, and the
                           per-optimizer leaderboard entries each run_*.py writes

The engine itself is zero-dependency stdlib; the frontend (React + Tailwind +
Framer Motion, in frontend/) is a normal Vite app with a real build step. Run:

    cd frontend && npm install && npm run build     # one-time / after any frontend edit
    cd .. && python server.py                        # http://127.0.0.1:8000

While actively developing the frontend, `npm run dev` (in frontend/) gives you
hot reload on :5173 and proxies /api to this server — see frontend/vite.config.js.
PORT=9000 python server.py to use a different port.

For production you'd put this behind a real WSGI/ASGI server or port these
handlers to FastAPI; the harness calls inside them don't change.
"""

import importlib.util
import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "frontend", "dist")
RESULTS_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)

from harness.tokens import count_tokens  # noqa: E402
from optimizers.context.trim import LexicalRelevance, annotate  # noqa: E402

# Relevance scorers are cached: lexical is cheap; embedding loads a model lazily
# on first use and is reused after that.
_LEXICAL = LexicalRelevance()
_EMBEDDING = None
_EMBEDDING_TRIED = False


def embeddings_available() -> bool:
    """True if sentence-transformers is importable (model loads on first use)."""
    return importlib.util.find_spec("sentence_transformers") is not None


def get_relevance(name: str):
    """Return (scorer, name_actually_used). Falls back to lexical if embedding
    isn't available, so the endpoint never fails just because a model is missing."""
    global _EMBEDDING, _EMBEDDING_TRIED
    if name == "embedding":
        if _EMBEDDING is None and not _EMBEDDING_TRIED:
            _EMBEDDING_TRIED = True
            try:
                from optimizers.context.trim import EmbeddingRelevance
                _EMBEDDING = EmbeddingRelevance()
            except Exception:
                _EMBEDDING = None
        if _EMBEDDING is not None:
            return _EMBEDDING, "embedding"
        return _LEXICAL, "lexical"
    return _LEXICAL, "lexical"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=WEB_DIR, **k)

    # ---- helpers ----
    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ---- routing ----
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json({"status": "ok", "embeddings": embeddings_available()})
        if path == "/api/results":
            return self._json(self._load_results())
        return super().do_GET()  # static files from web/

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/trim":
            return self._handle_trim()
        if path == "/api/dedup":
            return self._handle_dedup()
        if path == "/api/rag":
            return self._handle_rag()
        if path == "/api/distill":
            return self._handle_distill()
        if path == "/api/cache_check":
            return self._handle_cache_check()
        if path == "/api/compress":
            return self._handle_compress()
        self.send_error(404, "unknown endpoint")

    # ---- endpoints ----

    def _handle_compress(self):
        """Compress a conversation history and return the comparison."""
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        from harness.conversation import Turn, build_prompt, token_profile
        from optimizers.context.history import build_compressor

        system = req.get("system", "") or ""
        history = req.get("history", [])
        question = req.get("question", "") or ""
        strategy = req.get("strategy", "sliding_window")
        kwargs = req.get("strategy_kwargs", {}) or {}

        turns = [Turn(h.get("role", "user"), h.get("content", "")) for h in history]
        full_prompt = build_prompt(system, turns, question)
        full_tokens = count_tokens(full_prompt)

        try:
            compressor = build_compressor(strategy, **kwargs)
        except (ValueError, TypeError) as e:
            return self._json({"error": str(e)}, 400)

        comp_sys, comp_turns = compressor.compress(system, turns, question)
        comp_prompt = build_prompt(comp_sys, comp_turns, question)
        comp_tokens = count_tokens(comp_prompt)

        saved = max(0, full_tokens - comp_tokens)
        saved_pct = (100.0 * saved / full_tokens) if full_tokens else 0.0

        profile = token_profile(
            type('C', (), {"system": system, "turns": turns})()
        )

        return self._json({
            "strategy": strategy,
            "full_tokens": full_tokens,
            "compressed_tokens": comp_tokens,
            "tokens_saved": saved,
            "saved_pct": round(saved_pct, 2),
            "compressed_turns": [t.to_dict() for t in comp_turns],
            "growth_curve": profile,
        })

    def _handle_trim(self):
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        question = req.get("question", "") or ""
        context = req.get("context", "") or ""
        try:
            keep_ratio = float(req.get("keep_ratio", 0.5))
        except (TypeError, ValueError):
            return self._json({"error": "keep_ratio must be a number"}, 400)
        keep_ratio = min(1.0, max(0.05, keep_ratio))

        scorer, used = get_relevance(req.get("relevance", "lexical"))
        sentences = annotate(question, context, keep_ratio, scorer)
        kept = " ".join(s["text"] for s in sentences if s["keep"])

        before = count_tokens(context)
        after = count_tokens(kept)
        return self._json({
            "sentences": sentences,
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": max(0, before - after),
            "saved_pct": (100.0 * (1 - after / before)) if before else 0.0,
            "relevance_used": used,
        })

    def _handle_dedup(self):
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        from optimizers.context.dedup import annotate as dedup_annotate

        context = req.get("context", "") or ""
        try:
            threshold = float(req.get("threshold", 0.8))
        except (TypeError, ValueError):
            return self._json({"error": "threshold must be a number"}, 400)
        threshold = min(1.0, max(0.05, threshold))

        scorer, used = get_relevance(req.get("relevance", "lexical"))
        sentences = dedup_annotate(context, scorer, threshold)
        kept = " ".join(s["text"] for s in sentences if s["keep"])

        before = count_tokens(context)
        after = count_tokens(kept)
        return self._json({
            "sentences": sentences,
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": max(0, before - after),
            "saved_pct": (100.0 * (1 - after / before)) if before else 0.0,
            "relevance_used": used,
        })

    def _handle_rag(self):
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        from optimizers.context.token_aware_rag import annotate as rag_annotate

        question = req.get("question", "") or ""
        context = req.get("context", "") or ""
        try:
            max_tokens = int(req.get("max_tokens", 60))
            rank_weight = float(req.get("rank_weight", 0.3))
        except (TypeError, ValueError):
            return self._json({"error": "max_tokens and rank_weight must be numbers"}, 400)
        max_tokens = max(1, max_tokens)
        rank_weight = min(1.0, max(0.0, rank_weight))

        scorer, used = get_relevance(req.get("relevance", "lexical"))
        chunks = rag_annotate(question, context, scorer, max_tokens, rank_weight)
        kept = "\n".join(c["text"] for c in chunks if c["keep"])

        before = count_tokens(context)
        after = count_tokens(kept)
        return self._json({
            # reuse the "sentences" key so the same web-console renderer works
            # for trim/dedup/rag — a chunk is just a coarser unit.
            "sentences": [{"text": c["text"], "keep": c["keep"], "score": c["score"]} for c in chunks],
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": max(0, before - after),
            "saved_pct": (100.0 * (1 - after / before)) if before else 0.0,
            "relevance_used": used,
        })

    def _handle_distill(self):
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        from optimizers.prompt.distill import HeuristicDistiller

        instructions = req.get("instructions", "") or ""
        try:
            target_tokens = int(req.get("target_tokens", 60))
        except (TypeError, ValueError):
            return self._json({"error": "target_tokens must be a number"}, 400)
        target_tokens = max(1, target_tokens)

        distilled = HeuristicDistiller().distill(instructions, target_tokens)

        before = count_tokens(instructions)
        after = count_tokens(distilled)
        return self._json({
            "original": instructions,
            "distilled": distilled,
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": max(0, before - after),
            "saved_pct": (100.0 * (1 - after / before)) if before else 0.0,
            # The LLM backend needs a real provider + API key server-side,
            # which this public demo endpoint doesn't take from the browser —
            # see benchmarks/run_prompt_distill.py DISTILL=llm for that path.
            "distiller_used": "heuristic",
        })

    def _handle_cache_check(self):
        try:
            req = self._read_json()
        except Exception:
            return self._json({"error": "invalid JSON"}, 400)

        stored = req.get("stored_question", "") or ""
        new = req.get("new_question", "") or ""
        try:
            threshold = float(req.get("threshold", 0.9))
        except (TypeError, ValueError):
            return self._json({"error": "threshold must be a number"}, 400)
        threshold = min(1.0, max(0.0, threshold))

        scorer, used = get_relevance(req.get("relevance", "lexical"))
        sim = scorer.score(new, [stored])[0] if stored else 0.0
        hit = sim >= threshold

        request_tokens = count_tokens(new)
        return self._json({
            "similarity": round(float(sim), 4),
            "threshold": threshold,
            "hit": hit,
            "tokens_before": request_tokens,
            "tokens_after": 0 if hit else request_tokens,
            "tokens_saved": request_tokens if hit else 0,
            "relevance_used": used,
            "token_measurement": "local_prompt_tokens",
        })

    # Fixed display order — matches the order each optimizer was built in,
    # not whichever order the filesystem happens to list them.
    LEADERBOARD_FILES = [
        "token_aware_rag.json", "cache.json", "prompt_distill.json",
        "dedup.json", "trim.json",
    ]

    def _load_results(self):
        out = {"curve": None, "bench": None, "leaderboard": []}
        for fname, key in (("curve.json", "curve"), ("bench.json", "bench")):
            p = os.path.join(RESULTS_DIR, fname)
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        out[key] = json.load(f)
                except Exception:
                    pass

        for fname in self.LEADERBOARD_FILES:
            p = os.path.join(RESULTS_DIR, fname)
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        out["leaderboard"].append(json.load(f))
                except Exception:
                    pass
        return out

    def log_message(self, fmt, *args):
        # Quiet by default; uncomment to debug.
        # sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))
        pass


def main():
    if not os.path.exists(os.path.join(WEB_DIR, "index.html")):
        print(f"No build found at {WEB_DIR}.")
        print("Build the frontend first:")
        print("  cd frontend && npm install && npm run build")
        print("Then re-run this from token_optimizer/.")
        sys.exit(1)

    port = int(os.environ.get("PORT", "8000"))
    # 127.0.0.1 by default (local-only, matches every doc example above).
    # A deploy sets HOST=0.0.0.0 so the process accepts traffic from outside
    # the container/VM — binding 0.0.0.0 locally would needlessly expose the
    # dev server on your LAN, so it's opt-in, not the default.
    host = os.environ.get("HOST", "127.0.0.1")
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Token Meter engine → http://{host}:{port}")
    print(f"  web     : {WEB_DIR}")
    print(f"  results : {RESULTS_DIR}")
    print(f"  embeddings available: {embeddings_available()}")
    print("  Ctrl+C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()