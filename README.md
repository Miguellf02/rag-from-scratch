# RAG from scratch

[![CI](https://github.com/Miguellf02/rag-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Miguellf02/rag-from-scratch/actions/workflows/ci.yml)

Retrieval-Augmented Generation in a single commented Python file of 115 lines, with no framework and no cloud: split a document into chunks, embed them, retrieve the closest ones by cosine similarity, and have a local model answer from those chunks alone, or say it doesn't know. It uses `numpy` and `requests` against two models served by [Ollama](https://ollama.com). The corpus is a plain-English [explainer on Quantum Key Distribution](docs/qkd_explained.md), written with one topic per paragraph and some deliberately overlapping vocabulary, so it is easy to see what retrieval gets right and where it can go wrong.

The core follows the pattern from Tech With Tim's *RAG From Scratch in 50 Lines* video. This repo adds a purpose-written corpus, one-line error messages for a missing server or model, deterministic generation, offline unit tests in CI and end-to-end tests that check both the retrieved chunk and the answer.

I set the requirements and design and reviewed every function line by line. The code and the QKD explainer were written together with Claude Code.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once)"]
        docs["docs/*.md"] --> load["load_chunks()"] --> embed["embed()"] --> vectors[("vectors")]
    end
    subgraph Answering["Answering (per question)"]
        question["Question"] --> retrieve["retrieve()<br/>top 3 by cosine"] --> prompt["build_prompt()"] --> llm["ask_llm()"] --> answer["Answer"]
    end
    vectors --> retrieve
```

Each paragraph becomes a chunk, each chunk becomes a vector, and each question is matched against them. Both models run locally in Ollama.

### What retrieval sees

Every chunk scored against the question, on the same 0 to 1 scale. Blue bars are the three sent to the model.

![Chunk scores for "What is the QBER threshold for BB84?"](assets/scores_bb84.svg)

**Picked:** QBER (0.754), BB84 (0.733), Monitoring & anomaly detection (0.601). The right chunk wins, and the 11% figure is in it.

![Chunk scores for "What is the capital of France?"](assets/scores_france.svg)

**Picked:** Quantum repeaters & satellites (0.417), E91 (0.380), What is QKD (0.373). Nothing is relevant, yet three chunks are still sent: the scores are low and almost flat, with third and fourth place 0.001 apart. The model has to do the refusing.

Regenerate the charts with `uv run python plot_scores.py` (needs Ollama).

## Run it

Requires [uv](https://docs.astral.sh/uv/) and a running Ollama.

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
uv sync
uv run rag.py
```

Type a question. `q` or an empty line quits.

Settings are read from the environment, with these defaults:

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Base URL of the Ollama server |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model for chunks and questions |
| `CHAT_MODEL` | `qwen3:4b-instruct` | Model that writes the answer |
| `TOP_K` | `3` | Chunks retrieved per question |

Override them inline (`TOP_K=5 uv run rag.py`) or from a file:

```bash
cp .env.example .env    # edit as needed; .env is git-ignored
uv run --env-file .env rag.py
```

## Tests

```bash
uv run pytest           # offline unit tests (what CI runs)
uv run pytest -m e2e    # end-to-end tests against the real models
uv run ruff check .     # lint
```

**Unit tests** ([tests/test_unit.py](tests/test_unit.py)) need no Ollama: the HTTP call and the embedding function are monkeypatched. They cover paragraph splitting and title removal, cosine ranking and top-k truncation with hand-made vectors, the prompt (retrieved chunks, question and the refusal instruction), the error messages for an unreachable server and a missing model, and the environment overrides. CI runs them with ruff on every push and pull request to `main`.

**End-to-end tests** ([tests/test_rag.py](tests/test_rag.py)) are marked `e2e` and deselected by default. They ask five easy questions to the real models and check that the expected chunk is among those retrieved and that the answer contains the expected text. If Ollama is down they fail with a message saying so, rather than being skipped.

| Question | Expected in the answer |
|---|---|
| What is the QBER threshold for BB84? | 11% |
| How much light is lost per kilometre in optical fibre? | 0.2 dB/km |
| Which machine learning models can detect anomalies in QKD telemetry? | Isolation Forest or Autoencoder |
| What QBER does an intercept-resend attack on every signal cause? | 25% |
| What is the capital of France? | "I don't know" |

`uv run python -m tests.run_examples` writes the retrieved chunks and the model's full answers to [tests/results.md](tests/results.md).

## Design decisions

- **Cosine similarity on unit-length vectors.** Cosine compares direction, which carries the meaning, and ignores vector length. With normalized vectors, one matrix multiplication scores every chunk.
- **Title-only chunks are dropped.** A heading resembles every question and answers none, so it would crowd out useful chunks.
- **Retrieval always returns `TOP_K` chunks.** There is no score threshold; the prompt tells the model to answer from the context only and to say it doesn't know otherwise, so refusing is the model's job.
- **Generation is deterministic.** Temperature 0 and a fixed seed make the same question get the same answer, so the end-to-end tests are repeatable.
- **Ollama failures become one-line messages.** A connection error or a 404 for a missing model is turned into an error that says how to fix it (start Ollama, or `ollama pull <model>`), instead of a traceback.
- **The corpus overlaps on purpose.** Some topics share vocabulary (BB84 and E91 are written in parallel) to see whether retrieval confuses them.

## Limitations

- Vectors are kept in memory and recomputed on every start.
- Chunking relies on one topic per paragraph.
- Questions whose topic is spread over several paragraphs can retrieve the wrong chunks.
- With no score threshold, irrelevant chunks are always sent to the model, as the second chart shows.
