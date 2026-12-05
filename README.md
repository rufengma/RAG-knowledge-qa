# RAG Knowledge-Base Q&A

[![CI](https://github.com/rufengma/RAG-knowledge-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/rufengma/RAG-knowledge-qa/actions/workflows/ci.yml)

A clean, minimal Retrieval-Augmented Generation pipeline: ingest your documents
(PDF/Markdown/TXT/DOCX), index them with FAISS, and ask questions with cited answers.
Built as a portfolio project — readable code, real evals, no magic.

## Architecture

```mermaid
flowchart TB
    CLI(["cli.py<br/>ingest | retrieve | ask"]):::entry
    App(["app.py<br/>Streamlit chat UI"]):::entry

    subgraph Ingest["Indexing — offline"]
        direction LR
        Docs["data/sample_docs/<br/>PDF / Markdown / TXT / DOCX"]:::input
        Load["ingest.py<br/>load + chunk<br/>fixed | paragraph"]:::process
        Embed["embeddings.py<br/>sentence-transformers<br/>or OpenAI"]:::model
        Store["vectorstore.py<br/>FAISS index<br/>→ data/index/"]:::store
        Docs --> Load --> Embed --> Store
    end

    subgraph Query["Question answering — online"]
        direction LR
        Q(["question"]):::input
        Ret["retriever.py<br/>top-k: dense | bm25 | hybrid<br/>+ cross-encoder rerank"]:::process
        QA["qa.py<br/>cited answer<br/>'I don't know' if no match"]:::model
        Q --> Ret --> QA
    end

    subgraph Evals["Evaluation — offline"]
        direction LR
        Gold["eval/golden_qa.jsonl<br/>10 golden Q&A pairs"]:::input
        Eval["eval.py<br/>hit_rate@k · recall@k<br/>LLM-as-judge faithfulness"]:::output
        Results["eval/results.md<br/>regression tracking"]:::output
        Gold --> Eval --> Results
    end

    CLI -.-> Ingest
    CLI -.-> Query
    App -.-> Query
    Store -->|"chunks + scores"| Ret
    Ret -->|"retrieval metrics"| Eval

    classDef entry fill:#0F172A,stroke:#0F172A,color:#FFFFFF,stroke-width:0px
    classDef input fill:#EAF2FF,stroke:#3B82F6,stroke-width:1.5px,color:#1E3A8A
    classDef process fill:#E6F7F2,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef model fill:#FFF4E0,stroke:#F59E0B,stroke-width:1.5px,color:#78350F
    classDef store fill:#F3E8FF,stroke:#8B5CF6,stroke-width:1.5px,color:#4C1D95
    classDef output fill:#E8F5E9,stroke:#22C55E,stroke-width:1.5px,color:#14532D
    style Ingest fill:#F8FAFC,stroke:#CBD5E1,stroke-width:1.5px
    style Query fill:#FFFBEB,stroke:#FDE68A,stroke-width:1.5px
    style Evals fill:#F0FDF4,stroke:#BBF7D0,stroke-width:1.5px
```

Index once, then ask from the CLI (`python cli.py ask "…"`), the Streamlit UI
(`streamlit run app.py`), or run the offline evals (`python -m src.eval`).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Build the index from the sample docs (no API key needed)
python cli.py ingest data/sample_docs

# 2. Inspect retrieval (no API key needed)
python cli.py retrieve "What is RAG?"

# 3. Ask a question (needs OPENAI_API_KEY in .env)
cp .env.example .env   # then add your key
python cli.py ask "What is RAG?"

# 4. Run the eval suite (retrieval metrics need no API key)
python -m src.eval

# 5. Launch the web UI
streamlit run app.py
```

The chat UI keeps multi-turn conversation memory: follow-up questions ("tell me more about it") are answered in context — the last few turns are sent to the LLM only to resolve references, while every factual claim still has to come from the retrieved sources. Use **Clear chat history** in the sidebar to start a fresh conversation.

## Demo

The Streamlit UI (`streamlit run app.py`) works the same way as the CLI, with
a chat interface on top:

1. **Upload documents** in the sidebar (`.pdf` / `.md` / `.txt`) and click
   **Build index** — the sidebar shows the chunk count of the current index.
2. **Ask a question** in the chat box. The answer comes back with its sources
   listed underneath, each with a relevance score.
3. **Ask a follow-up** ("tell me more about it", "what about chunking?") —
   the last few turns are passed along as context so follow-ups resolve
   references, while every factual claim still has to come from the retrieved
   sources. **Clear chat history** in the sidebar starts a fresh conversation;
   **Export chat history (JSONL)** downloads the conversation as one JSON
   object per turn (question, answer, cited sources with scores), so it can be
   reviewed later or fed back into the golden-set eval.

Sample run over the bundled sample docs (same question, CLI form):

```text
$ python cli.py ask "What is RAG?"

Retrieval-Augmented Generation (RAG) is a technique that combines information
retrieval with text generation: instead of relying solely on a language model's
parametric memory, the system first retrieves relevant documents from an
external knowledge base and then conditions the answer on them [2]. It addresses
two problems — a fixed knowledge cutoff and hallucination: the knowledge base
can be updated at any time without retraining, and grounding the answer in
retrieved passages makes the output verifiable [2].

Sources:
  [1] rag_concepts.md (section 1) — score 0.578
  [2] rag_concepts.md (section 1) — score 0.504
  [3] evaluating_rag.md (section 1) — score 0.412
  [4] vector_databases.md (section 1) — score 0.280
```

The answer above was generated through a local OpenAI-compatible endpoint
(`LLM_BASE_URL`); point it at OpenAI, Ollama, or vLLM to use a real model.
When no chunk scores above the relevance threshold, the answer is
"I don't know based on the provided documents." instead of a guess — try
`python cli.py ask "What is the capital of France?"` to see the refusal.

## CLI reference

All flags, as shown by `python cli.py <command> --help`:

| Command | Flags | Notes |
|---|---|---|
| `ingest <docs_dir>` | — | Builds the FAISS index from `.pdf`/`.md`/`.txt`/`.markdown`/`.docx` files in the folder. Chunking and embedding come from `.env` (`CHUNK_STRATEGY`, `CHUNK_SIZE`, `EMBEDDING_PROVIDER`…). |
| `ingest-url <url>` | — | Fetches one HTML or plain-text web page, strips it to text (scripts/styles dropped), and builds the FAISS index from it. The URL itself is stored as the chunk source, so citations point back to the page. |
| `ask "<question>"` | `--rerank`, `--hyde` | Generates a cited answer (needs `OPENAI_API_KEY`). Without `--rerank` it uses the `RERANK` env setting; `--hyde` expands the query with a hypothetical answer passage first. |
| `retrieve "<question>"` | `--top-k N`, `--strategy {dense,bm25,hybrid}`, `--rerank`, `--hyde` | Retrieval only; no LLM needed unless `--hyde` is on. `--top-k` overrides `TOP_K` (default 5); `--strategy` overrides `RETRIEVAL_STRATEGY` (default `dense`); `--rerank` forces cross-encoder reranking on. |
| `python -m src.eval` | `--golden PATH`, `--judge`, `--judge-model MODEL`, `--top-k K [K …]`, `--strategy {dense,bm25,hybrid}`, `--rerank`, `--hyde` | Evaluates on the golden set (default `eval/golden_qa.jsonl`). `--judge` adds the LLM-as-judge faithfulness check (needs API key); `--judge-model` picks the judge model, overriding `JUDGE_MODEL` / `LLM_MODEL` — use a stronger model than the answer model when you want a stricter verdict; `--top-k` sweeps several depths in one run; `--hyde` measures HyDE query expansion on the same metrics. |

```bash
python cli.py ingest data/sample_docs
python cli.py retrieve "What is RAG?" --top-k 3 --strategy hybrid --rerank
python cli.py ask "What is RAG?" --rerank
python cli.py retrieve "What is RAG?" --hyde
python -m src.eval --strategy hybrid --rerank --top-k 1 3 5 10
python -m src.eval --hyde --top-k 1 3 5   # measure the HyDE gain on the golden set
```

## Configuration

All settings live in `src/config.py` and are overridable via environment
variables or a `.env` file (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for `ask`, the UI, `--judge`, and `--hyde`. Not needed for ingest/retrieval/eval. |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint (Ollama, vLLM, Together…) |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model for answer generation |
| `JUDGE_MODEL` | *(empty)* | Chat model for the `--judge` faithfulness check; empty = reuse `LLM_MODEL` (a stronger model gives stricter verdicts) |
| `EMBEDDING_PROVIDER` | `local` | `local` (sentence-transformers) or `openai` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Used when `EMBEDDING_PROVIDER=openai` |
| `EMBED_BATCH_SIZE` | `32` | Texts per embedding call during ingest; smaller batches keep each OpenAI request under its per-request input limit and bound local-model memory |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `CHUNK_STRATEGY` | `fixed` | `fixed` or `paragraph` |
| `TOP_K` | `5` | Retrieved chunks per query |
| `RETRIEVAL_STRATEGY` | `dense` | `dense` (FAISS cosine), `bm25` (keyword), or `hybrid` (weighted-sum fusion) |
| `HYBRID_ALPHA` | `0.4` | Dense weight in hybrid fusion (`0` = pure BM25, `1` = pure dense) |
| `RERANK` | `false` | `true` to rerank first-stage candidates with a cross-encoder |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Cross-encoder model for reranking |
| `RERANK_CANDIDATES` | `20` | First-stage candidate pool size to rerank |
| `HYDE` | `false` | `true` to expand the query with a HyDE hypothetical answer passage before retrieval (needs API key) |
| `HYDE_MODEL` | *(empty)* | Chat model for the HyDE passage; empty = reuse `LLM_MODEL` |
| `USAGE_LOG` | *(empty)* | JSONL path for per-query usage logging (tokens + latency); empty = disabled |

Changing the embedding model invalidates the index — the loader checks the
stored model name and tells you to re-run ingest.

### Query usage log

Set `USAGE_LOG=data/usage.jsonl` to append one JSON line per answered question:

```json
{"timestamp": "2026-10-09T14:12:03+00:00", "question": "What is RAG?",
 "model": "gpt-4o-mini", "grounded": true, "num_sources": 3,
 "prompt_tokens": 812, "completion_tokens": 64, "total_tokens": 876,
 "latency_ms": 1234.5}
```

Refusals ("I don't know") are logged too, with `null` token counts and
`grounded: false` — useful for spotting hard questions. Token counts are `null`
when the provider's response omits `usage`. Disabled by default.

## Evaluation

`eval/golden_qa.jsonl` holds 10 golden Q&A pairs over the sample docs, each
labeled with the source file(s) a good retriever should surface.

```bash
python -m src.eval                    # retrieval metrics only
python -m src.eval --judge             # + LLM-as-judge faithfulness (needs API key)
python -m src.eval --judge --judge-model gpt-4o   # stricter judge than the answer model
python -m src.eval --top-k 1 3 5 10   # sweep retrieval depth
```

Retrieval metrics (no LLM needed):

- **hit_rate@k** — fraction of questions with ≥1 expected doc in top-k
- **recall@k** — fraction of expected docs found in top-k

To compare chunking strategies: change `CHUNK_STRATEGY`/`CHUNK_SIZE` in `.env`,
re-run `python cli.py ingest data/sample_docs`, then `python -m src.eval`.
Record the table in `eval/results.md` to track regressions.

Every push and pull request runs the unit tests and the golden-set eval on
GitHub Actions (`.github/workflows/ci.yml`): install deps, `pytest tests/`,
build the index from `data/sample_docs`, then `python -m src.eval` with both
the `dense` and `hybrid` strategies — no API key needed.

## Hybrid retrieval

Dense embeddings sometimes miss keyword-heavy queries (acronyms, error codes,
product names). `RETRIEVAL_STRATEGY=hybrid` fuses dense cosine scores with an
in-house BM25 implementation (`src/hybrid.py`, no extra dependency): both
candidate lists are min-max normalized and combined as
`alpha * dense + (1 - alpha) * bm25` with `alpha = HYBRID_ALPHA`.

```bash
python cli.py retrieve "What are HNSW and IVF used for?" --strategy hybrid
python -m src.eval --strategy hybrid        # eval with hybrid retrieval
python -m src.eval --strategy bm25          # BM25 only, no embeddings needed
```

`HYBRID_ALPHA=0.4` is the default because a sweep on the golden set showed it
fixes the acronym miss (hit_rate@3: 90% → 100%) without regressing anything
dense already got right; `0.5` reintroduced a miss on this small corpus.
Re-tune it on your own golden set for real corpora. Pure BM25 (`bm25`) is
useful when you want keyword search without loading an embedding model.

## Cross-encoder reranking

Bi-encoder scores (dense cosine, BM25) are cheap but coarse. `--rerank` adds
a second stage: fetch a larger candidate pool (`RERANK_CANDIDATES`, default 20)
with the first-stage strategy, then score each (query, chunk) pair jointly
with a cross-encoder (`src/rerank.py`, default
`cross-encoder/ms-marco-MiniLM-L6-v2`, downloaded once and cached). The pool
is reordered down to the final top-k. The original first-stage `score` is kept
on each chunk (so the relevance threshold in `qa.py` still works on cosine
scores); the cross-encoder logit is exposed as `rerank_score`.

```bash
python cli.py retrieve "What are HNSW and IVF used for?" --strategy hybrid --rerank
python -m src.eval --strategy hybrid --rerank   # measure the gain on the golden set
```

Reranking costs one model load (~80 MB, CPU-friendly) and ~20 ms per
(query, chunk) pair, so keep it behind the flag (or `RERANK=true`) and off the
hot path when latency matters. On the sample golden set, hybrid + rerank
keeps hit_rate@3 at 100% with more stable top-1 ordering (see
`eval/results.md`).

## HyDE query expansion

Short questions embed far from the long passages that answer them. HyDE
(Hypothetical Document Embeddings, `src/hyde.py`) asks the LLM to write a
short passage that *would* answer the question, then embeds that passage
instead of the raw question — the hypothetical answer is stylistically much
closer to the real chunks, so dense (and hybrid) retrieval finds them more
easily. BM25 benefits too: the passage adds on-topic keywords the short
question never contained. When reranking is also on, the cross-encoder
still scores candidates against the original question, not the guess.

```bash
python cli.py retrieve "What is RAG?" --hyde        # see the passage + top-k
python cli.py ask "What is RAG?" --hyde             # ask with HyDE retrieval
python -m src.eval --hyde --top-k 1 3 5             # measure it on the golden set
```

HyDE costs one extra LLM call per query (temperature 0.2, a cheap model is
fine — set `HYDE_MODEL` to override `LLM_MODEL`), so it stays off by
default (`HYDE=false`). Enable it via `--hyde` or `HYDE=true` after the eval
run above shows a real gain on your corpus; on a tiny sample golden set the
difference may be within noise.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: Index was built with embedding model '...'` | You changed `EMBEDDING_MODEL` or `EMBEDDING_PROVIDER` after ingesting; the stored index no longer matches | Re-run `python cli.py ingest data/sample_docs` |
| `ValueError: OPENAI_API_KEY is not set — copy .env.example to .env and add your key.` | `ask` / the Streamlit UI needs an LLM, but no key is set | `cp .env.example .env` and add your key (retrieval-only commands don't need one) |
| `ValueError: OPENAI_API_KEY is required for --judge` | `python -m src.eval --judge` calls an LLM as judge | Set `OPENAI_API_KEY`, or drop `--judge` for retrieval metrics only |
| `ValueError: Env var TOP_K must be an int, got '...'` | A numeric setting in `.env` isn't a number | Fix the value (e.g. `TOP_K=5`) — the config parser validates ints/floats on load |
| Retrieval returns stale answers after editing docs | The index is only rebuilt on `ingest` | Re-run `python cli.py ingest data/sample_docs` after changing any document |
| First run is slow | Embedding and rerank models download on first use (~80–90 MB each) | Wait for the initial download; subsequent runs use the local cache |
| Pointing at a local LLM (Ollama/vLLM) fails | `LLM_BASE_URL`/`LLM_MODEL` not overridden | Set `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=<your model>` in `.env` |

## Project layout

```
├── app.py              # Streamlit UI: upload docs, chat with citations
├── cli.py              # CLI: ingest | ingest-url | ask | retrieve
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py       # env-based settings
│   ├── ingest.py       # load pdf/md/txt/docx + web URL + chunking (fixed, paragraph)
│   ├── embeddings.py   # local (sentence-transformers) / OpenAI embeddings
│   ├── vectorstore.py   # FAISS wrapper + disk persistence
│   ├── retriever.py    # top-k retrieval: dense / bm25 / hybrid fusion (+ rerank, + HyDE)
│   ├── hybrid.py       # in-house BM25 index (no extra dependency)
│   ├── hyde.py         # HyDE query expansion: hypothetical answer passage via LLM
│   ├── rerank.py       # cross-encoder second-stage reranking
│   ├── qa.py           # RAG chain: cited answers + "I don't know" fallback
│   ├── prompts.py      # system prompt + prompt assembly (history, sources)
│   ├── usage.py        # per-query token/latency JSONL logging (USAGE_LOG)
│   ├── chat_export.py  # chat-history -> JSONL export (one object per turn)
│   └── eval.py         # golden-set eval: retrieval metrics + LLM judge
├── tests/              # pytest suites: ingest / eval / usage / config / hyde / qa / chat_export
├── data/
│   ├── sample_docs/    # 4 short markdown docs so the demo works out of the box
│   └── index/          # built FAISS index (gitignored)
└── eval/
    ├── golden_qa.jsonl # 10 golden Q&A pairs
    └── results.md      # (you) paste eval tables here over time
```

## Roadmap

- [x] Hybrid retrieval: BM25 + dense with weighted-sum fusion (alpha tunable via `HYBRID_ALPHA`)
- [x] Reranker stage (cross-encoder) before generation (`--rerank`)
- [ ] Semantic chunking strategy
- [x] Multi-query / HyDE query expansion (`--hyde`, `src/hyde.py`)
- [ ] Dockerfile + one-command demo
- [ ] Persisted eval history with charts in `eval/results.md`

## License

MIT — see [LICENSE](LICENSE).
