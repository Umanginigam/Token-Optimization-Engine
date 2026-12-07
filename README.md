# Token Optimization Engine

> **Same answers. Fewer tokens. Measured, not claimed.**

[![python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![tests](https://img.shields.io/badge/tests-94%20passing-brightgreen.svg)](#quick-start)

A measurement harness, seven optimizers, and a web console that cut LLM token
usage **and report the quality it costs you** — with real model calls, not
just mock estimates.Python backend with a lightweight dependency footprint, React frontend.

> **Status: working research prototype.** The benchmarks are real and
> reproducible; the bundled server is a local dev server, not a hardened
> production service. See [Limitations](#limitations).

---

## Why this exists

An LLM bill is driven by three things: how big each prompt is, how often the
model is called, and how much the model costs per token. Most "token
optimizer" tools attack only the first — and report savings without saying
what quality they traded away.

This project attacks all three, and **refuses to report a saving without its
quality cost beside it**. The measurement layer is the product.

---

## Results (real Groq calls, `llama-3.1-8b-instant`)

| Optimizer | Tokens saved | Quality | Verdict |
|---|---|---|---|
| **Token-Aware RAG** — pack chunks into a budget, not top-K | 50.1% | EM/F1 100→100 | held |
| **Semantic Cache** — reuse answers above a similarity threshold | 46.7% | EM/F1 100→100 | held |
| **Prompt Distillation** — compress the system prompt once, reuse forever | 43.7% | EM 100→33, F1 100→51 | **real cost** |
| **Context Trim** — keep the most relevant sentences | 13.9% | EM/F1 100→100 | held |
| **Context Dedup** — drop near-duplicate sentences | 6.7% | EM/F1 100→100 | held |

These are also the numbers the web console's leaderboard shows out of the
box — they're written by the benchmark scripts themselves into
`results/*.json`, not hand-typed into this table. Re-run any
`benchmarks/run_*.py` and both this data and the leaderboard update.

**Two honest findings worth calling out**, not hiding:

- **Prompt distillation's default (heuristic) backend genuinely hurts
  quality.** It only truncates sentences by keyword density, so it can drop a
  real behavioral rule (e.g. "keep answers short") and the model's answers
  drift out of the expected format. The LLM-based backend
  (`DISTILL=llm`) fixed this in testing — 31.7% saved with **zero** quality
  loss — but it isn't the default, so the number above is what a first-time
  user actually gets.
- **Model routing is mechanism-only.** `optimizers/call/routing.py` and its
  cost model (`PricedClient`, `CascadeClient`) are real and tested, but
  `benchmarks/run_routing.py` runs against synthetic stand-in models, not a
  live provider — it isn't in the table above because it hasn't been
  validated against a real model yet.

Sample sizes here are small (n=6–20) — enough to prove the mechanism and
catch a quality regression, not a statistically powered claim. See
[Limitations](#limitations).

---

## Quick start

Everything lives in the `token_optimizer/` directory.

```bash
git clone https://github.com/Umanginigam/Token-Optimization-Engine.git
cd Token-Optimization-Engine/token_optimizer
pip install -r requirements.txt
```

### Run the web console

```bash
cd frontend && npm install && npm run build   # one-time, or after any frontend edit
cd .. && python server.py
# open http://127.0.0.1:8000
```

One process serves the built React app *and* the real Python engine on the
same origin (no CORS). Five live tabs — Trim, Dedup, Token-Aware RAG, Prompt
Distill, Cache — each call the real algorithm, not a mock; a Dashboard view
shows the leaderboard, a savings-vs-quality chart with confidence bands, and
a cost calculator.

Developing the frontend? `cd frontend && npm run dev` gives hot reload on
`:5173`, proxied to this server for `/api/*` (see `frontend/vite.config.js`).

### Run the tests

```bash
python -m pytest -q
# 94 passed
```

### Run a benchmark

```bash
python benchmarks/run_trim.py              # offline mock client, instant, no key
python benchmarks/run_cache.py
python benchmarks/run_dedup.py
python benchmarks/run_token_aware_rag.py
python benchmarks/run_prompt_distill.py
python benchmarks/run_bench.py              # combined table with confidence intervals
python benchmarks/run_sweep.py              # keep_ratio curve + recommendation
```

Add a real model to any of them:

```bash
LLM_PROVIDER=groq LLM_API_KEY=<your-key> LLM_MODEL=llama-3.1-8b-instant \
  python benchmarks/run_token_aware_rag.py
```

Groq has a free tier — get a key at [console.groq.com/keys](https://console.groq.com/keys).
Each script's docstring documents its own env vars (`KEEP_RATIO`, `THRESHOLD`,
`TARGET_TOKENS`, `DATASET=squad|hotpot`, ...). Results land in
`results/<name>.json`; reload the web console and the leaderboard picks them up.

---

## The confidence guard

This is the part worth pointing at first.

A savings number alone is not decision-grade — on a small sample, a handful
of questions landing differently can swing F1 by more than the "saving"
you're being sold. `harness/stats.py` computes a paired bootstrap confidence
interval on every quality delta `run_bench.py` and `run_sweep.py` report, and
labels a result `ns` (not significant) when that interval spans zero —
i.e. the quality change is indistinguishable from noise — versus `real` when
it isn't:

```
cache  th=0.95     saved=46.7%   F1 Δ = +0.0   → ns     no loss detected (see MDE)
trim   keep=0.20   saved=73.0%   F1 Δ = -17.3  → real    ✗ genuinely worse
```

`ns` means no loss was *detected*, not that there is none. At small n the
interval is wide, so `ns` is close to the default answer. That is why every
sweep point also carries an **MDE** (minimum detectable effect): the smallest
F1 drop this run could reliably have seen. It is estimated from the baseline's
per-example F1 spread with Student t values, and reported as `unknown` when
it can't be estimated (fewer than 2 examples, or a baseline with no spread).

The web console's Dashboard chart renders this directly: mint points are
`ns` (no loss detected), amber points are a real cost, blue points are a real
gain, and grey points have no saved interval (`unknown`) — never read grey
as safe.

### When `run_sweep.py` recommends a setting

The recommender is deliberately strict. A `keep_ratio` is only recommended
when **both** hold:

1. the low end of its F1-delta interval stays above `-MAX_F1_DROP`, and
2. its MDE is known and no larger than `MAX_F1_DROP` — the run had enough
   examples to see a drop that size.

Otherwise the sweep prints `NO RECOMMENDATION` and the reason for each point.
**Expect that on small runs.** Per-example F1 is mostly 0 or 1, so its spread
is large: with a typical spread the MDE is roughly 26 F1 points at `N=25` and
roughly 13 at `N=100`. With the default `MAX_F1_DROP=2.0`, getting a
recommendation takes thousands of examples. The curve, intervals and MDE in
`curve.json` are still worth reading; the tool just won't call a point safe
when the run couldn't have caught a loss. Raise `N`, or raise `MAX_F1_DROP`
to a drop you'd genuinely accept.

---

## How it works

Every optimizer is a plugin into one evaluation loop:

```
dataset → prompt → model → score (EM + F1) → aggregate → CI + verdict
```

**`optimizers/context/`** — reshape the context before it's sent:
- `trim.py` — ranks sentences by relevance to the question (TF-IDF cosine, or
  embeddings via `sentence-transformers`), keeps the top `keep_ratio`
  fraction, preserves reading order.
- `dedup.py` — walks sentences in order, drops one if it's a near-duplicate
  (cosine similarity ≥ threshold) of one already kept. Reuses the same
  relevance-scorer interface as `trim.py`.
- `history.py` — four conversation-compression strategies (sliding window,
  windowed summary, turn-relevance, and adaptive token-budget packing) for
  the "history you resend every turn" cost problem.
- `token_aware_rag.py` — packs retrieved RAG chunks into a token budget
  instead of a fixed top-K, blending relevance with the retriever's own rank.

**`optimizers/prompt/`** — `distill.py` compresses a system prompt **once**
(not per-request) — either extractively (free, offline) or by asking the
model to rephrase its own instructions (`DISTILL=llm`).

**`optimizers/call/`** — change how the model is called:
- `cache.py` — reuses answers for semantically similar requests; a hit costs
  ~0 tokens. Cached answers are scored against the *new* request's gold
  answer, so a too-loose threshold shows up as falling F1, not just a rising
  hit rate.
- `routing.py` — cheap model for easy requests, escalate only when needed.
  `PricedClient` attaches a $/1M-token rate; `CascadeClient` honestly charges
  for *both* calls on escalation, because you really do pay for the failed
  cheap attempt.

**`composition/stack.py`** composes optimizers into one pipeline: cache
wraps the model (a hit skips everything downstream), trim shrinks what's
left, so misses pay the trimmed price and hits pay nothing.

**`harness/`** is the measurement engine everything above plugs into —
`client.py` (mock/Ollama/Groq/OpenAI-compatible), `dataset.py`,
`runner.py`/`pipeline.py` (the eval loop), `scoring.py` (SQuAD EM/F1),
`stats.py` (bootstrap CIs), `report.py` (tables, CSV/JSON, the leaderboard
writer), `bench.py`/`sweep.py` (the two combined-benchmark scripts).

### Frontend + backend in one process

```
browser (React)             server.py                 optimizers/ · harness/
  POST /api/trim    ───────► trim.annotate()  + count_tokens()
  POST /api/dedup   ───────► dedup.annotate()
  POST /api/rag     ───────► token_aware_rag.annotate()
  POST /api/distill ───────► HeuristicDistiller().distill()
  POST /api/cache_check ───► relevance.score() + threshold check
  GET  /api/results ───────► results/*.json (sweeps, benchmarks, leaderboard)
  GET  /api/health  ───────► embeddings_available()
  (static files)    ◄──────  frontend/dist/
```

Same origin, no CORS — the browser calls the exact same Python code the CLI
uses.

---

## Project layout

```
token_optimizer/
  server.py                 serves frontend/dist/ + /api endpoints, one process
  harness/                  measurement engine (client, dataset, runner, scoring, stats, report)
  optimizers/
    context/                trim, dedup, history, token_aware_rag
    prompt/                 distill
    call/                   cache, routing
  composition/
    stack.py                composes optimizers into one pipeline
  benchmarks/                run_*.py — one CLI entry point per optimizer
  tests/                     94 tests over scoring, optimizers, and the harness
  frontend/                  React + Vite + Tailwind + Framer Motion console
    src/components/          Sandbox (5 live panels) + Dashboard (leaderboard, chart, calculator)
  results/                   *.json seed data the leaderboard/chart read (committed on purpose)
  configs/                   sample YAML configs
```

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `mock` | `mock` / `ollama` / `groq` / `openai` / `openai_compatible` |
| `LLM_API_KEY` | — | API key (groq / openai / openai_compatible) |
| `LLM_MODEL` | provider default | model override |
| `REQUEST_DELAY` | `0` | seconds between calls (helps on free-tier rate limits) |
| `MAX_RETRIES` | `6` | retries on 429 / 5xx |
| `DATASET` | `sample` | `sample` / `squad` / `hotpot` |
| `N` | `100` | dataset examples |
| `RELEVANCE` | `lexical` | `lexical` / `embedding` |
| `KEEP_RATIO` | `0.5` | trim: context fraction kept |
| `RATIOS` | `0.9,…,0.2` | sweep: comma-separated keep_ratios to test |
| `TRIM_MODE` | `sentence` | sweep: `sentence` (fraction of sentences) / `token_budget` (fraction of tokens) |
| `MAX_F1_DROP` | `2.0` | sweep: largest F1 drop you'd accept; also the MDE a point needs to be recommended |
| `THRESHOLD` | `0.8`–`0.95` | dedup / cache similarity threshold (per-script default) |
| `MAX_TOKENS` | `60` | token-aware RAG: packing budget |
| `TARGET_TOKENS` | `60` | prompt distill: target size |
| `DISTILL` | `heuristic` | `heuristic` / `llm` |
| `OUTDIR` | `results` | output directory |
| `PORT` | `8000` | server port |

---

## Adding your own optimizer

Two seams, both measured identically by `evaluate()`:

```python
# 1. shrink the context before the prompt is built
def my_transform(question: str, context: str) -> str: ...
Pipeline(client, context_transform=my_transform)

# 2. change how the model is called (cache, route, price)
class MyClient(LLMClient):
    def generate(self, prompt, meta=None) -> GenerationResult: ...
```

Wire a `benchmarks/run_my_optimizer.py` around it (copy `run_dedup.py` as a
template) and it'll pick up `evaluate()`, `compare()`, and
`write_leaderboard_entry()` for free — the web console's leaderboard picks up
any `results/<name>.json` automatically.

---

## Limitations

Stated plainly, because a benchmark you can't trust is worse than none:

- **Sample sizes are small.** n=6–20 per optimizer above. Enough to prove the
  mechanism works and catch a real quality regression on real examples — not
  a statistically powered, publishable claim. `run_bench.py` / `run_sweep.py`
  add confidence intervals for the next step up, and `run_sweep.py` refuses
  to recommend a setting when the run is too small to detect a
  `MAX_F1_DROP`-sized loss (see [When `run_sweep.py` recommends a
  setting](#when-run_sweeppy-recommends-a-setting)).
- **`server.py` is a dev server**, built on Python's `http.server`, which its
  own docs note isn't hardened for production — no auth, no rate limiting, no
  request-size cap. Fine locally; see [Deployment](#deployment) for what
  changes if you expose it publicly.
- **Model routing isn't real-model tested** (see Results above) — the cost
  mechanics are proven offline against synthetic stand-ins only.
- **Heuristic prompt distillation can genuinely hurt quality** — it's the one
  optimizer here where the default configuration has a measured, real cost,
  not a theoretical one. Use `DISTILL=llm` if you need this in production.
- **Two models tested**, both via Groq (`openai/gpt-oss-20b`,
  `llama-3.1-8b-instant`) — results may differ on other models. One early test
  with `gpt-oss-20b` (a reasoning model) silently returned an empty
  compression because it spent its whole completion budget on hidden
  reasoning; `LLMDistiller`'s fallback caught it, but it's a real thing to
  watch for with reasoning models generally.

---

## Deployment

The frontend is a static build (`frontend/dist/`); the backend is a single
Python process with no external services required (SQLite-free, no queue, no
cache server — `mock`/`ollama`/`groq` clients are all it needs). That makes
it deployable as one small container or one long-running process behind a
reverse proxy — see the deployment guide for the exact steps and a
production-hardening checklist (the stdlib dev server needs a couple of
changes before it's exposed publicly).

