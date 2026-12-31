# CuePilot

[![CI](https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)
![node](https://img.shields.io/badge/node-22-339933?logo=node.js&logoColor=white)
[![release](https://img.shields.io/github/v/release/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant)](https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant/releases/latest)
[![gateway image](https://img.shields.io/badge/ghcr.io-gateway%20amd64%20%2B%20arm64-2496ed?logo=docker&logoColor=white)](https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant/pkgs/container/cuepilot-real-time-hybrid-autonomous-assistant)

A real-time desktop copilot that streams grounded answers over a single full-duplex
WebSocket. Electron/React client, FastAPI gateway, hybrid **BM25 + pgvector** retrieval,
streamed tool calling, and first-class handling of backpressure, cancellation, reconnect,
and infrastructure loss.

[Case study](https://www.mahnoorzaffar.dev/#case-cuepilot)

The thesis: real-time AI is a **transport and retrieval problem** before it is a prompt
problem. Tokens arrive out of order or not at all, clients are slower than models, providers
rate-limit, caches go stale, and a socket dies mid-sentence. This repo treats those as the
product, not as edge cases.

```
183 tests + 15 service-gated · ruff clean · tsc clean · renderer 253 KiB / 78 KiB gzip
```

---

## At a glance

| | |
|---|---|
| **Transport** | One ordered `/ws/stream` socket carrying typed JSON frames, both directions |
| **Retrieval** | Parallel BM25 and dense search fused with reciprocal rank fusion (`k=60`), capped at one chunk per document |
| **Generation** | OpenRouter (OpenAI-compatible SSE) with a deterministic offline mock |
| **Tool loop** | `kb_search`, `kb_open`, `now`, `kb_stats`; validated schemas, bounded iterations |
| **Backpressure** | Server coalesces to ~16 ms frames and drops frames, never text; client batches per animation frame |
| **State** | Sessions hot in memory, mirrored to Redis, journaled to Postgres; `kb_version` invalidates retrieval caches |
| **Observability** | OTel spans plus an in-process trace ring at `/api/traces/{id}`; cumulative-bucket latency histograms per replica at `/api/metrics` and Prometheus text at `/metrics` |
| **Ships as** | Multi-arch gateway image on GHCR and macOS DMGs (unsigned by default; notarized when `CSC_LINK` and Apple credentials are configured) |
| **Runs offline** | No API key, no Docker, no model download required |

---

## Architecture

```mermaid
flowchart LR
  subgraph Client["Electron desktop"]
    direction TB
    UI["React UI<br/>transcript · sources · metrics"]
    Hook["useCueStream<br/>handshake · reconnect · batching"]
    Mic["AudioWorklet<br/>16-bit PCM"]
    Main["Main process<br/>hotkeys · clipboard · CSP"]
    UI --> Hook
    Mic --> Hook
    Main -. contextBridge .-> UI
  end

  Hook <-->|"/ws/stream · ordered JSON frames"| WS

  subgraph Gateway["FastAPI gateway"]
    direction TB
    WS["Connection<br/>handshake · heartbeat · auth"]
    Out["OutboundStream<br/>16 ms coalescer · bounded queue"]
    Agent["Agent<br/>retrieval → prompt → tool loop"]
    Retriever["HybridRetriever"]
    BM25["BM25 index"]
    Dense["Dense search"]
    RRF["RRF fusion · k=60"]
    Sessions["SessionManager"]

    WS --> Out
    WS --> Agent
    Agent --> Retriever
    Retriever --> BM25
    Retriever --> Dense
    BM25 --> RRF
    Dense --> RRF
    WS --> Sessions
  end

  Agent --> Provider["Provider<br/>OpenRouter SSE · mock · fallback chain"]
  Provider --> LLM["Hosted model"]
  Dense --> PG[("Postgres<br/>pgvector · HNSW")]
  Sessions --> Redis[("Redis<br/>cache · pub/sub · session mirror")]
  Sessions --> Journal[("Postgres<br/>sessions · turns journal")]
  Gateway --> Telemetry["OTel spans<br/>metrics · trace ring"]
```

Everything is built once in the FastAPI lifespan and stored on `app.state.runtime`.
The WebSocket handler and REST routes share the same graph; nothing constructs clients
per request.

---

## A turn, end to end

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant G as Gateway
  participant A as Agent
  participant R as Retriever
  participant P as Provider
  participant J as Journal

  C->>G: hello {session_id?}
  G-->>C: ready {session_id, kb_version}
  opt session resumed
    G-->>C: history (last 20 messages)
  end

  C->>G: prompt {id, text, options}
  G-->>C: ack
  G->>A: run(turn)

  par Retrieval and warm-up overlap
    A->>R: search(prompt)
  and
    A->>P: warm()
  end
  R-->>A: fused hits + timings
  A-->>C: retrieval {hits, explain, degraded}

  A->>P: stream(system + history, tools)
  P-->>A: first delta
  A-->>C: delta (flushed immediately, no window)

  P-->>A: tool_calls
  A-->>C: tool_call_start
  A->>R: dispatch tools (concurrent)
  A-->>C: tool_call_result

  A->>P: stream(messages + tool results)
  P-->>A: deltas
  A-->>C: delta (coalesced to ~16 ms)
  A-->>C: done {ttft_ms, total_ms, usage}
  G-)J: enqueue turn (write-behind, never blocks the stream)
```

Ordering is a transport guarantee, not a merge algorithm:

```
ack → retrieval? → (delta | tool_call_start | tool_call_result)* → done | aborted | error
```

The server flushes buffered text before any control or terminal frame. The client flushes
pending text before applying `done`/`error`/`aborted`/`history`. Deltas carry a monotonic
`seq` per turn. See [docs/PROTOCOL.md](docs/PROTOCOL.md) for every frame and close code.

---

## What is actually hard here

| Problem | Mechanism | Where |
|---|---|---|
| A slow client must not corrupt the answer | Coalesce deltas into ~16 ms frames; on a full queue drop the **frame** and re-queue its text | `server/app/ws/outbound.py` |
| TTFT must not pay for batching | The first delta bypasses the flush window; the client paints it immediately | `outbound.py`, `useCueStream.ts` |
| A cancel must stop the upstream bill | Cancel the turn task; the provider's `async with` closes the SSE response | `agent.py`, `connection.py` |
| Abort may land on another replica | Publish `turn.abort` on Redis pub/sub; the owning replica cancels | `runtime.py`, `bus.py` |
| Ingest must invalidate every cached result | Cache key embeds `kb_version`; ingest publishes `kb.invalidate` | `orchestrator.py`, `api/kb.py` |
| One retriever can be down | `gather(return_exceptions=True)`; fuse the survivor and report `degraded` | `orchestrator.py` |
| A mid-stream retry would duplicate text | Retries and model fallback happen **only before the first token** | `openrouter.py`, `registry.py` |
| Postgres/Redis may not exist | In-process exact-cosine store and TTL cache/bus with identical interfaces | `infra/db.py`, `infra/cache.py`, `infra/bus.py` |
| Schema and embedding width can drift | Templated SQL, advisory-locked runner; a parameter change rebuilds through a down file | `infra/migrations.py`, `app/migrations/` |

---

## Measured results

Generated by `server/bench/run_bench.py` on the machine that produced
[docs/METRICS.md](docs/METRICS.md). Retrieval is reported twice: once with the
dependency-free hash proxy (`make bench`) and once with a real semantic embedder
(`make bench-semantic` → [docs/METRICS.semantic.md](docs/METRICS.semantic.md)).
Every number is produced by running this code; none is hand-entered.

The evaluation corpus is deliberately larger and harder than the demo knowledge base:
**412 documents → 796 chunks**, including 12 hand-written hard negatives and near-miss
identifiers, queried by **100 hand-labelled queries** (30 identifier, 54 paraphrase,
16 near-miss).

| Retrieval metric (recall@5, 100 queries) | Hash proxy | Semantic (`model2vec`) |
|---|---|---|
| BM25 only | 87.0% [80–93] | 87.0% [80–93] |
| Dense only | 83.0% [76–90] | 81.0% [73–89] |
| **Hybrid (RRF, k=60)** | **87.0%** [81–93] | **88.0%** [81–94] |
| Hybrid vs. best single retriever | +0.0 pp [−5, +5] | +1.0 pp [−4, +7] |
| Hybrid vs. dense only | +4.0 pp [0, +9] | **+7.0 pp [+1, +13]** |
| Paraphrase recall (BM25 → hybrid) | 75.9% → 77.8% | 75.9% → 77.8% |
| Union recall (either single retriever answers) | 89.0% | **92.0%** |
| Fusion gap (single retriever found, hybrid lost) | 4 | 5 |
| Retrieval latency, hybrid p50 / p95 | 1.9 / 2.5 ms | 1.8 / 2.3 ms |

Brackets are 95% percentile-bootstrap intervals over the 100 labelled queries
(2,000 resamples, paired for comparisons). One query is 1 pp, so read the interval,
not the point.

| System metric | Result |
|---|---|
| Client-observed TTFT, mock provider with a fixed 120 ms first byte | p50 **~124 ms**, p95 **~130 ms** |
| Gateway overhead above the provider's first byte | p50 **~1.0 ms**, p95 **~1.1 ms** |
| Delta coalescing, 300 tokens @ ~90 tok/s | **151 frames** (−49.7%), lossless, 0 drops |
| Renderer JS heap, idle | **9.5 MB**, 139 DOM nodes |
| Renderer process working set, idle | **80.1 MB** |
| Renderer bundle | **253 KiB JS / 78 KiB gzip**, 18.5 KiB CSS / 4.4 KiB gzip |

### What these numbers do and do not say

- **TTFT is a gateway claim, not a model claim.** With a deterministic mock whose first byte
  is fixed at 120 ms, the client sees ~124 ms and the gateway adds ~1 ms. A hosted model's
  TTFT is provider-dependent; the defensible column is the overhead.
- **The hybrid edge over BM25 is inside the noise band; the edge over dense is not.**
  With 100 queries, 1 pp is one query. The paired bootstrap puts hybrid − BM25 at
  +1.0 pp with a 95% CI of −4 to +7 (semantic) and +0.0 pp with −5 to +5 (hash); both
  include zero. Hybrid − dense is +7.0 pp [+1, +13], which does exclude zero. So the
  defensible claim is "fusion recovers queries dense alone misses", not "hybrid beats
  BM25". The interval is part of the result, not a disclaimer.
- **The +15–25% hybrid target is not reproduced, and the reason is now measurable.**
  With a real semantic embedder hybrid beats the best single retriever by **+1.0 pp**
  (88.0% vs 87.0%), an interval that includes zero. The two retrievers are strongly
  complementary — at least one answers **92 of 100** queries — but unweighted RRF
  captures only 88, so **fusion, not coverage, is the bottleneck**. On this
  identifier-dense KB BM25 already reaches 87%, leaving 13 pp of headroom; a 15–25%
  *relative* lift is not available without a better fusion rule or a reranker. The
  measured +1.0 pp, with its interval, is reported rather than a tuned number.
- **The semantic embedder is a runtime path, not a benchmark-only stand-in.**
  `CUEPILOT_EMBEDDING_PROVIDER=local` runs `model2vec` inside the gateway. The schema
  width follows the model (`VECTOR(256)` for `potion-base-8M`), and switching back to
  the hash or hosted path rebuilds the derived table through a down migration. With
  the lexical hash proxy the hybrid is +0.0 pp over BM25; with `model2vec` it is
  +1.0 pp over BM25 and +7.0 pp over dense-only, and near-miss recall returns to 100%.
- **The expanded benchmark exposed a real retrieval bug, now fixed.** A long document
  could contribute several chunks and fill the top-5, crowding the answer out; fusion now
  caps chunks per document (`retrieval_max_chunks_per_doc`, default 1). That is a product
  fix, not a benchmark trick — returning three chunks of one document is the wrong answer.
- **Memory is the renderer JS heap, not process RSS.** The sub-50 MB target is met by the
  9.5 MB heap. Chromium's renderer working set is 80.1 MB and all Electron processes total
  ~247 MB; that baseline belongs to the runtime, not the React tree.

---

## Quickstart

Two ways in. Both run without an API key: the gateway falls back to the deterministic mock
provider and the hash embedder, and still exercises retrieval, the tool loop, and streaming.

### Try it without cloning

The gateway image is published for `linux/amd64` and `linux/arm64`:

```bash
docker run --rm -p 8000:8000 \
  ghcr.io/mahnoor-zaffar/cuepilot-real-time-hybrid-autonomous-assistant:latest
```

It boots degraded (in-process vector store, cache, bus) with no Postgres or Redis, seeds the
62-chunk knowledge base, and is ready in about two seconds:

```bash
curl -s localhost:8000/api/health | jq '.status, .kb.chunks'
# "degraded"
# 62
```

The desktop client is an unsigned macOS build on the
[releases page](https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant/releases/latest):
`cuePilot-0.1.0-arm64.dmg` for Apple Silicon, `cuePilot-0.1.0.dmg` for Intel. This repo has
no Apple certificate configured, so the published DMGs are not notarized and the first
launch needs **right-click → Open** (or
`xattr -dr com.apple.quarantine /Applications/cuePilot.app`). Setting `CSC_LINK` and the
Apple credentials in the release environment signs and notarizes the DMGs automatically.

### From source

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Node 20+. Docker is optional.

```bash
git clone https://github.com/Mahnoor-Zaffar/CuePilot-Real-Time-Hybrid-Autonomous-Assistant.git
cd CuePilot-Real-Time-Hybrid-Autonomous-Assistant

make setup            # server/.venv + desktop/node_modules + tooling, creates .env
docker compose up -d  # pgvector on 5433, Redis on 6380 (optional)
make server           # gateway on http://127.0.0.1:8000
make desktop          # Electron + Vite, second terminal
```

Ask *"What does CUE-E1042 mean?"*. The answer streams with source cards, a `kb_search` tool
chip, and per-turn TTFT. **Enter** sends, **Shift+Enter** adds a line, **Stop** cancels
mid-stream.

No Docker? The gateway starts degraded on in-process stores. No API key? It runs the
deterministic mock provider and still exercises retrieval, the tool loop, and streaming.
For a real model, set:

```bash
CUEPILOT_OPENROUTER_API_KEY=sk-or-...
CUEPILOT_LLM_MODEL=openai/gpt-4o-mini
```

The provider speaks the OpenAI chat-completions dialect, so any compatible endpoint works
via `CUEPILOT_OPENROUTER_BASE_URL`.

To build the container or the installer locally:

```bash
docker build -t cuepilot-gateway server/   # 82 MB, runs as uid 10001
cd desktop && npm run package:mac          # -> release/cuePilot-0.1.0*.dmg
```

### Configuration

Every setting is `CUEPILOT_<UPPER_SNAKE>`; the full reference is [`.env.example`](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `CUEPILOT_OPENROUTER_API_KEY` | unset | Enables the hosted provider; otherwise mock |
| `CUEPILOT_LLM_MODEL` | `openai/gpt-4o-mini` | Primary model |
| `CUEPILOT_LLM_FALLBACK_MODELS` | 2 models | Tried in order before the first token |
| `CUEPILOT_OPENAI_API_KEY` | unset | Real embeddings + Whisper transcription |
| `CUEPILOT_EMBEDDING_PROVIDER` | `auto` | `auto` \| `openai` \| `hash` \| `local` (`local` = offline `model2vec`) |
| `CUEPILOT_LOCAL_EMBEDDING_MODEL` | `minishlab/potion-base-8M` | Static model for the `local` provider |
| `CUEPILOT_DATABASE_URL` | `…@127.0.0.1:5433/cuepilot` | pgvector store; migrated on boot |
| `CUEPILOT_REDIS_URL` | `redis://127.0.0.1:6380/0` | Cache, pub/sub, session mirror |
| `CUEPILOT_SESSION_JOURNAL_ENABLED` | `true` | Write sessions and turns through to Postgres |
| `CUEPILOT_SESSION_JOURNAL_QUEUE` | `256` | Bounded write-behind queue; checkpoints drop, terminal turns spool |
| `CUEPILOT_SESSION_JOURNAL_DRAIN_S` | `3.0` | Graceful-shutdown drain budget for the journal worker |
| `CUEPILOT_TURN_CHECKPOINT_INTERVAL_MS` | `250` | Streaming checkpoint cadence; a hard crash loses at most one interval |
| `CUEPILOT_SESSION_JOURNAL_SPOOL_PATH` | `data/journal-spool.ndjson` | Local NDJSON spill for terminal writes when the queue or Postgres fails |
| `CUEPILOT_SESSION_JOURNAL_SPOOL_MAX_BYTES` | `8000000` | Spool cap; full means the terminal write falls back to the Postgres outbox |
| `CUEPILOT_SESSION_JOURNAL_SPOOL_CACHE_TTL_S` | `3600` | TTL for the shared-cache spool used when local disk and the outbox are unavailable |
| `CUEPILOT_RATE_LIMIT_CONNECT_ATTEMPTS` | `30` | Per-client connection opens per window |
| `CUEPILOT_RATE_LIMIT_MAX_CONNECTIONS` | `200` | Per-replica concurrent socket cap |
| `CUEPILOT_RATE_LIMIT_TRUST_FORWARDED_FOR` | `false` | Use the left-most `X-Forwarded-For` hop (only behind a trusted proxy) |
| `CUEPILOT_RATE_LIMIT_IDENTITY_HEADER` | unset | Trusted header carrying client identity (operator-controlled) |
| `CUEPILOT_RATE_LIMIT_SESSION_TURNS` | `30` | Per-session turn budget per window (`0` disables) |
| `CUEPILOT_RATE_LIMIT_SESSION_TOKENS` | `120000` | Per-session token budget per window; caps `max_tokens` and cuts the stream mid-answer (`0` disables) |
| `CUEPILOT_RATE_LIMIT_WINDOW_S` | `60` | Window length for the sliding counters and budgets |
| `CUEPILOT_API_TOKEN` | unset | Static bearer token for REST and `?token=` for WS |
| `CUEPILOT_AUTH_JWT_SECRET` | unset | Enables HS256/384/512 JWT verification; the configured claim becomes the rate-limit identity |
| `CUEPILOT_AUTH_JWT_AUDIENCE` / `_ISSUER` | unset | Optional `aud` / `iss` checks |
| `CUEPILOT_AUTH_JWT_IDENTITY_CLAIM` | `sub` | Claim used as the client identity |
| `CUEPILOT_ALLOW_DEGRADED_INFRA` | `true` | Fall back instead of failing startup |
| `CUEPILOT_OTEL_EXPORTER` | `none` | `none` \| `console` \| `otlp` |

The schema is owned by `server/app/migrations/` and applied on boot under a Postgres
advisory lock, so replicas can start together. Each file records only the parameters it
declares, so a parameter change — today, the embedding width — rebuilds just the file that
owns it: the runner applies the matching `.down.sql`, re-runs the file, and bumps
`kb_meta.version` so cached results keyed on the old vectors are dropped. A migration that
alters objects from an earlier one declares that with a `-- requires: 001` header, and a
rebuild cascades only through that declared graph. The journal (`002`) declares neither, so
an embedding-width rebuild leaves the turn history intact. Run it as its own step with
`make migrate`. Editing an already-applied file fails startup by design.

---

## Quality gates

```bash
make check        # ruff + tsc (renderer, electron, e2e) + 183 tests (+15 service-gated) + docs gate
make test-local   # real semantic embedder tests (needs: cd server && uv sync --extra local)
make migrate      # apply SQL migrations without booting the gateway
make bench        # regenerate docs/metrics.json and docs/METRICS.md
make measure-idle # desktop idle footprint -> desktop/bench/idle.json
make e2e          # production Electron build against a real gateway on :8000
make metrics      # measure-idle, then bench
```

`make check` runs the same steps as CI. The workflow in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) fans them out: the server suite on
Python 3.11 and 3.12 against the locked `uv.lock`, a migration job against a real
`pgvector` service (apply, idempotent re-run, dimension rebuild, two replicas racing, a
journal round-trip and a transcript surviving an embedding-width rebuild),
a job that installs the `local` extra and exercises the real semantic embedder, the
renderer typecheck and production build on Node 22 (plus a smoke check of the system-audio
capability policy), a desktop end-to-end job that starts a mock gateway and drives the
production Electron build under `xvfb-run`, and a docs gate that parses every
Mermaid diagram and resolves every relative link. `scripts/check-docs.mjs` uses mermaid's
own grammar under jsdom, so a broken diagram fails the build instead of shipping as a
broken image.

[`.github/workflows/release.yml`](.github/workflows/release.yml) gates both artefacts on the
test suite, then publishes the multi-arch image to GHCR and cross-builds both DMGs on
`macos-15`. Pushing a `v*` tag turns that run into a GitHub Release with the installers
attached — `v0.1.0` is the current one.

Tests are hermetic: they point Postgres and Redis at `127.0.0.1:1`, so every fallback path
runs on every invocation and health correctly reports `degraded`.

| Area | Coverage |
|---|---|
| Protocol | Frame parsing, defaults, invalid input, server frame builders |
| Streaming | Coalescing is lossless; control frames ordered before `done`; full queue drops frames not text |
| Retrieval | Exact-identifier ranking, fused provenance, cache invalidation on version bump, single-retriever degradation |
| Agent | Tool loop, history append, rate-limit error frame, no retry after first token, cancellation |
| WebSocket | Handshake, abort, reconnect + history replay, unknown session, bad frame, audio ack, auth, rate limit, per-replica cap, limiter fail-open |
| Journal | Queue drops, checkpoint replacement, stale-turn recovery, terminal spool + replay, write retry/failure counters, cache-miss recovery, Postgres round-trip, orphan turn insert |
| API | Health (limits + journal), search, ingest + invalidation, metrics/traces after a turn, cross-replica merge semantics |
| Desktop | Production Electron build against a real gateway: connect, streamed answer + retrieval sources, New session, hotkey IPC into the draft, preload guards, audio capability report |

---

## Failure model

Handled explicitly, with detection and recovery documented per case:

| Failure | Behavior |
|---|---|
| Gateway unreachable | Full-jitter reconnect: `max(250 ms, rand · min(8 s, 250 · 2ⁿ))`, 8 attempts |
| Server restart mid-turn | Reconnect, resume session, replay last 20 messages; the partial turn is restored and marked `interrupted` |
| Connection flood | Sliding-window per-client limit + per-replica cap + per-session turn/token budgets; `client_rate_limited` / `connection_cap` / `session_turn_budget` / `session_token_budget`, close `4429` |
| Provider 429 / 5xx | Retry with backoff → pre-token model fallback → typed retryable error |
| Provider dies after first token | No retry; terminal error, partial answer preserved |
| Tool timeout / bad args | Error result fed to the model; turn continues |
| One retriever down | Fuse the survivor; `degraded` surfaced in frame and UI |
| Postgres / Redis absent | In-memory store / cache / bus; health reports degraded. Sessions stay mirror-only and `journal.backend` is `none` |
| Journal queue full | Checkpoints drop (`journal.dropped`); terminal turns spool to local disk, then the durable Postgres outbox, then the shared cache, then refuse new prompts (`journal_unavailable`); the stream never blocks on durability |
| Hard crash mid-turn | Streaming checkpoints every 250 ms; stale rows are marked `interrupted` on the next read and restored with a `checkpointed_at` timestamp |
| Postgres lost mid-session | Redis still serves the hot session; resume falls back to a new session only once both are gone |
| Multiple replicas | `/metrics` renders this replica only; Prometheus scrapes every replica and aggregates. `/api/metrics` labels itself `aggregation.mode = per_instance` |
| Token budget exhausted mid-answer | The stream is cut with `finish_reason = token_budget` and a non-retryable `session_token_budget` error; the partial answer is kept and usage is recorded from the estimate |
| Slow client | Drop delta frames, re-queue text; control frames wait |
| Silent client | Heartbeat timeout closes `4408`; client reconnects |

Full matrix, including stale-context invalidation and audio failures:
[docs/FAILURE_MODES.md](docs/FAILURE_MODES.md).

---

## Repository layout

```
server/
  app/
    ws/           protocol · connection lifecycle · coalescing writer · sessions · journal · audio
    llm/          provider interface · OpenRouter SSE · mock · fallback chain · agent · tools
    retrieval/    tokenizer · BM25 · embedder (hash/http/local) · chunking · RRF · orchestrator
    infra/        cache · event bus · pgvector / memory store · migration runner
    migrations/   numbered SQL up/down files (schema lives here)
    telemetry/    metrics registry · OTel spans · in-memory trace ring
    api/          health · KB ingest/search/stats · metrics · traces
  bench/          reproducible harness · 100 labelled queries · bootstrap stats · opt-in BEIR subset
  scripts/        migrate.py (apply schema without booting)
  tests/          server suite: 183 run, 15 service-gated
  Dockerfile      multi-stage image, 82 MB, unprivileged, healthchecked
desktop/
  src/            React UI + useCueStream (the entire client transport)
  electron/       main process (hotkeys, clipboard, CSP, display-media audio) + preload
  e2e/            Playwright: production Electron build against a real gateway
  scripts/        measure-idle.cjs · check-audio.cjs
docs/             architecture · protocol · failure modes · generated metrics
scripts/          check-docs.mjs (mermaid + link gate) · test-git-hooks.sh
.githooks/        opt-in prepare-commit-msg attribution hook (`make hooks`)
CONTRIBUTING.md   setup · commit style · attribution · PR flow
.github/          CI (server matrix · migrations · local embedder · redis · prometheus · desktop · desktop e2e · docs · hook) and release
```

---

## Design decisions

**One socket, many frame types.** A single ordered channel makes text/tool/terminal ordering
a property of the transport. Separate channels need a merge protocol and still race.

**Coalesce on both ends, fast-path the first token.** The server caps outbound frames near
60/s; the client paints once per animation frame. Both bypass batching for the first delta so
TTFT is not an artifact of the batching strategy.

**Drop frames, not tokens.** A full send queue sheds a delta frame and re-queues its text.
Only a wedged client at the 64k buffer cap loses characters, and that is counted.

**Never retry after the first token.** Mid-stream retry duplicates text. Retries and model
fallback are strictly pre-output.

**Version the cache, not the process.** `kb_version` in the key makes ingest self-invalidating;
`kb.invalidate` rebuilds other replicas' BM25 indexes. No flush-all, no stale reads.

**Degrade loudly.** Health, `/api/metrics`, `retrieval.degraded`, and the UI all name the
fallback backend. A degraded system that looks healthy is worse than an outage.

**RRF over a cross-encoder.** No training, no second forward pass, invariant to BM25/cosine
score scales; one O(n) pass over the candidate pool. The benchmark shows the remaining
precision is a *fusion* problem, not a coverage one: the two retrievers jointly answer 92%
of queries, but unweighted RRF captures 88%. A weighted fusion or a reranker is the next
lever, not the first.

**One chunk per document in the fused window.** A long document is split into several
chunks, and without a cap a single document can fill the top-k and crowd out the answer.
The cap is applied after ranking and before truncation, so relevance order is unchanged.

### At 100× the load

Move lexical search into Postgres (`tsvector`/`pg_trgm`) or OpenSearch so replicas stop
building private BM25 indexes. Replace the O(n) memory fallback with the real ANN path only.
Partition the turn journal by session and age, and stream it to an analytics sink instead
of reading it back one session at a time. Scrape every replica from Prometheus or OTLP and
aggregate there; the gateway reports per-replica snapshots rather than pretending to compute
exact fleet-wide quantiles in-process. Add a reranker. Concurrent turns per session would
need per-turn outbound queues and an explicit merge policy — the current single-active-turn
rule is a deliberate simplification.

---

## Limitations

The transport, retrieval, tool loop, cancellation, reconnect/resume, durable journal, and
audio capture are real. The rest is scoped on purpose:

| Limit | What that means |
|---|---|
| **Durability is bounded, not guaranteed** | A hard crash loses at most one checkpoint interval. Terminal turns try the local spool (capped at 8 MB), then the Postgres `turn_outbox`, then the shared cache; the cache tier depends on Redis persistence. When all three reject a write, `durability_degraded` refuses new prompts with retryable `journal_unavailable` until a write or replay succeeds. |
| **Per-replica connection cap and metrics** | The concurrent connection cap is local because `ws_active` is a process gauge. Rate limiting is shared through Redis when available and per-replica with the in-memory fallback. Metrics are per replica and histogram percentiles are bucket-resolution; Prometheus aggregates scrapes and computes fleet quantiles. |
| **Token estimates are calibrated, not exact** | The mid-stream cutoff starts at `chars / 4` and adapts to provider-reported usage, but it is still an estimate; the terminal `usage` frame prefers provider numbers. A turn can overshoot the session budget by the residual estimation error. |

The four original operational gaps — per-client rate limiting, partial-turn crash recovery,
droppable journal writes, per-worker metrics — and the follow-up roadmap items are closed:
Prometheus alert rules plus OTLP export (`deploy/`), outbox depth/age/dead-letter gauges,
token-estimate calibration, RS256/JWKS auth with rejected-handshake audit logging, and the
optional token-bucket limiter. The remaining operational bounds are documented in
[docs/FAILURE_MODES.md](docs/FAILURE_MODES.md#known-gaps).

---

## Reading order

1. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components, turn lifecycle, retrieval, tradeoffs
2. [docs/PROTOCOL.md](docs/PROTOCOL.md) — every frame, ordering guarantees, close codes
3. [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md) — what breaks, how it is detected, what happens
4. [docs/METRICS.md](docs/METRICS.md) — generated benchmark report
5. [deploy/README.md](deploy/README.md) — Prometheus scrape config, alert rules, OTLP collector

For a 10-minute review: `server/app/ws/outbound.py`, `server/app/llm/agent.py`,
`server/app/retrieval/orchestrator.py`, then `desktop/src/useCueStream.ts`.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the `make check` gate, commit
style, and the opt-in `Assisted-by: OpenCode` attribution hook.

---

## License

[MIT](LICENSE).
