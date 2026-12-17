# askpeps

[![CI](https://github.com/reubennf/askpeps/actions/workflows/ci.yml/badge.svg)](https://github.com/reubennf/askpeps/actions/workflows/ci.yml)
[![Retrieval eval](https://github.com/reubennf/askpeps/actions/workflows/retrieval-eval.yml/badge.svg)](https://github.com/reubennf/askpeps/actions/workflows/retrieval-eval.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/reubennf/askpeps)

Ask a question about Python and get a short answer grounded in the PEPs (Python Enhancement Proposals), with a citation for every claim, or an honest "I couldn't find this in the PEPs." Everything runs on free models: local embeddings, and answers from the Gemini API free tier or a fully local model through Ollama.

**Live demo: [huggingface.co/spaces/reubennf/askpeps](https://huggingface.co/spaces/reubennf/askpeps)**. Ask a question, switch the search method to see retrieval change the answer, and open "How good is it?" for the eval results. It runs on a free CPU Space, so the first visit after a quiet spell takes a minute to wake up.

```text
$ askpeps search "pattern matching guard" --mode bm25 -k 3

1. [21.797] PEP 653: Precise Semantics for Pattern Matching > Guards
   https://peps.python.org/pep-0653/#guards
   Guards translate to a test following the rest of the translation: case pattern if guard: [...]
2. [20.490] PEP 642: Explicit Pattern Syntax for Structural Pattern Matching > Guards
   https://peps.python.org/pep-0642/#guards
   This PEP retains the guard clause semantics proposed in PEP 634. However, the syntax is [...]
3. [18.967] PEP 634: Structural Pattern Matching: Specification > Guards
   https://peps.python.org/pep-0634/#guards
   If a guard is present on a case block, once the pattern or patterns in the case block succeed, [...]
```

`askpeps ask` sends the best passages to the LLM and prints the answer with `[n]` markers, the cited sections with links, and the tokens used. The example above also shows why the answer step matters: plain keyword search puts a draft (PEP 653) and a rejected proposal (PEP 642) above the one that defines the feature (PEP 634), so the prompt makes the model say when a PEP was rejected or withdrawn.

It is a complete retrieval augmented generation (RAG) system: ingestion, hybrid search with a reranker, cited generation with a free LLM (Gemini or a local Ollama model), an HTTP API with a web page, Docker, and an evaluation suite that measures every retrieval choice.

## Results

Measured on [`evals/questions.jsonl`](evals/questions.jsonl): 71 hand-written questions over 753 PEPs (16,312 chunks). 35 use the PEPs' own words ("keyword"), 26 describe the problem in everyday words without the key terms ("paraphrase"), and 10 can't be answered from the PEPs.

### Retrieval

A hit means a PEP that answers the question is among the top results. These numbers come from the [Retrieval eval workflow](.github/workflows/retrieval-eval.yml), which reruns them on every change to retrieval code or the eval set.

| Mode | Hit@1 | Hit@5 | MRR@10 | Hit@5 (keyword) | Hit@5 (paraphrase) | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| `bm25` | 60.7% | 83.6% | 0.709 | 94.3% | 69.2% | 0.2 ms |
| `dense` | 63.9% | 93.4% | 0.760 | 100.0% | 84.6% | 23.0 ms |
| `hybrid` | 62.3% | 91.8% | 0.743 | 97.1% | 84.6% | 24.3 ms |
| `hybrid+rerank` | 65.6% | 95.1% | 0.791 | 100.0% | 88.5% | 2099.9 ms |

Latency is measured on a 2-core GitHub Actions runner (CPU only) and covers retrieval only, not the LLM call.

What this shows:

- **Embeddings matter most for paraphrased questions.** BM25 finds 94% of keyword questions but only 69% of paraphrased ones, because they don't contain the PEP's words. Dense search raises paraphrases to 85%.
- **Plain hybrid search did not beat dense search here.** Equal-weight fusion lets BM25's misses on paraphrased questions push good dense results down (91.8% vs 93.4% Hit@5). I report it as measured rather than tuning it away; a weighted fusion is the obvious next experiment.
- **The reranker is the best on every metric** (95.1% Hit@5, MRR 0.791, 100% of keyword questions) and fixes the fusion problem. It is also the slowest: about 2 s per query on a 2-core CPU, because the cross-encoder reads 30 question and passage pairs. Reranking fewer candidates or using a GPU would cut that.
- **Hit@1 is much lower than Hit@5** (about 65%). Sometimes the first result is a closely related PEP, such as a draft or rejected alternative proposal (like PEP 653 and PEP 642 in the search example above). It still gives the answer model useful context, but it shows why the answer step needs to check PEP status.

### Answers

`askpeps eval-answers` answers every question, then a judge model grades each answer against a reference answer (correct?) and against the retrieved passages (faithful, meaning nothing made up?). It also checks that unanswerable questions get declined, counts citations that point at passages that were never retrieved, and counts tokens with [llmbudget](https://github.com/reubennf/llmbudget).

Default pipeline (`hybrid+rerank`, top 6 passages), answers from `gemini-3.5-flash-lite`, graded by `gemma-4-31b-it`, all on the Gemini API free tier:

| Model | Correct | Correct or partial | Faithful | Cites a gold PEP | Declines unanswerable | Wrongly declines | Invalid citations | Tokens / query | p50 latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 70.5% | 91.8% | 96.6% | 93.1% | 100.0% | 4.9% | 0 | 1,572 | 1.2 s |

Latency is the answer call on the free tier (p95 6.7 s); it does not include retrieval.

What this shows:

- **No made-up sources.** 0 invalid citations across 71 questions, and 93% of answers cite a PEP that actually answers the question.
- **It declines when it should.** All 10 off-topic questions got "I couldn't find this in the PEPs", and it wrongly declined only 3 of 61 answerable ones. For two of those three, the right PEP was not among the 6 passages the model saw, so declining was the honest outcome. One of them shows a gap in my retrieval metric: Hit@5 counts distinct PEPs, but the model gets 6 chunks, and here all 6 came from one wrong PEP (PEP 611). Limiting chunks per PEP is a cheap fix to try next.
- **"Partial" is mostly incompleteness, not error.** Most partial grades are answers that are correct but leave out part of the reference (for example, explaining `except*` without its exact semantics). A larger answer model would likely raise "Correct" more than any retrieval change.
- **Faithfulness failures are real and worth reading.** 2 of 58 graded answers stated something the passages don't support: one garbled an example (`Literal[2]` "must equal 3") and one invented a support period. Both are in [`answers-gemini-3.5-flash-lite.json`](evals/results/answers-gemini-3.5-flash-lite.json) with the judge's reasons.
- **Rejected PEPs are a trap.** One wrong answer described PEP 722 (rejected) instead of PEP 723 (accepted) for inline script metadata, even though the prompt asks the model to flag status. This is the clearest next thing to fix, for example by ranking accepted PEPs above rejected alternatives.

To reproduce:

```bash
export GEMINI_API_KEY=...          # free from https://aistudio.google.com/apikey
uv run askpeps eval-answers
```

The free tier limits requests per day and per model (`gemini-3.8-flash`, for example, allows only 20 a day), so the run saves each graded answer as it goes and resumes where it stopped if you rerun it. To grade with a different judge, pass `--judge-model`, or `--judge-provider ollama` to grade fully locally.

You can also skip building the index: [`evals/results/search-results.jsonl`](evals/results/search-results.jsonl) holds the top 6 chunk ids per question from the CI retrieval run, and `--search-results evals/results/search-results.jsonl` replays them, so the answer eval needs only the chunk file and an API key. That is how the table above was produced. The [Answer eval workflow](.github/workflows/answer-eval.yml) runs the whole thing in GitHub Actions if you add `GEMINI_API_KEY` as a repository secret.

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>top 50]
    Q --> D[Dense search<br/>bge-small, Qdrant<br/>top 50]
    B --> F[Reciprocal Rank<br/>Fusion]
    D --> F
    F --> R[Cross-encoder<br/>rerank top 30]
    R --> C[Top 6 chunks,<br/>numbered]
    C --> L[Gemini or<br/>local Ollama model]
    L --> V[Check and renumber<br/>citations]
    V --> A[Answer with<br/>sources]
```

1. **Ingest** (`askpeps download`, `askpeps index`): download the PEP sources from [python/peps](https://github.com/python/peps), strip the reStructuredText markup, split each PEP by section, and pack paragraphs into chunks of up to 220 words. Each chunk is embedded locally with `BAAI/bge-small-en-v1.5` and stored in Qdrant.
2. **Retrieve**: run both BM25 and dense search, merge the two rankings with Reciprocal Rank Fusion, and rerank the top 30 with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
3. **Generate**: send the top 6 chunks, numbered `[1]` to `[6]` with their PEP title and status, to the LLM. It must reply in JSON (`found`, `answer`) with a `[n]` citation after each sentence. Every citation is then checked against the passages that were actually sent: numbers that point nowhere are dropped and counted, and the rest are renumbered in order of use, so the source list always matches the text.

## Quickstart

```bash
cp .env.example .env              # add a free GEMINI_API_KEY (search works without it)
docker compose up --build         # builds the index into the image, then serves on :8000
```

Open http://localhost:8000 for the web page, or http://localhost:8000/docs for the API.

Without Docker, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run askpeps download && uv run askpeps index    # embeds 16k chunks on CPU: 35 min on a 2-core CI runner
uv run askpeps ask "Why was the walrus operator added?"
uv run askpeps search "pattern matching guard" --mode bm25   # retrieval only, no API key
uv run askpeps eval-retrieval                                 # retrieval results table
uv run askpeps serve
```

### API

| Endpoint | Does |
| --- | --- |
| `POST /ask` `{"question": "...", "mode": "hybrid+rerank"}` | Answer, sources with excerpts, tokens and timings |
| `POST /search` `{"query": "...", "k": 6, "mode": "bm25"}` | The retrieved chunks only (no LLM call) |
| `GET /results` | The eval tables as JSON, for the web page |
| `GET /health` | Index size and which features are on |

`mode` is optional and one of `bm25`, `dense`, `hybrid`, `hybrid+rerank` (default), so you can compare them live.

### Configuration

Settings are environment variables (see [`.env.example`](.env.example)). The main ones: `ASKPEPS_PROVIDER` (`gemini` or `ollama`), `ASKPEPS_MODEL` (default `gemini-3.5-flash-lite`, or `gemma4:e4b` for Ollama), `ASKPEPS_THINKING_LEVEL` (for thinking models such as `gemini-3.8-flash`), `ASKPEPS_TOP_K` (default 6) and `ASKPEPS_QDRANT_URL` to use a Qdrant server instead of the embedded store.

### Fully local, no key at all

```bash
ollama pull gemma4:e4b             # Gemma 4 E4B, Apache 2.0, runs on a laptop
ASKPEPS_PROVIDER=ollama uv run askpeps ask "Why was the walrus operator added?"
```

Set `OLLAMA_HOST` if Ollama runs somewhere other than `localhost:11434`. Any Ollama model that supports structured output works, and `eval-answers --judge-provider ollama --judge-model <model>` grades locally too.

## Design notes

Why things are the way they are, and what I would say about them in a review.

- **Hybrid search, because each half fails differently.** BM25 is excellent when the question uses the PEP's own words (`removeprefix`, `except*`) and useless when it doesn't. Embeddings catch paraphrases ("cut a known beginning off a string") but blur exact identifiers. Reciprocal Rank Fusion merges the two lists using only ranks, so I never have to compare a BM25 score with a cosine similarity.
- **A reranker on a short list.** A cross-encoder reads the question and passage together, so it is far more accurate than comparing two separate embeddings, but too slow to run on 16,000 chunks. Running it only on the fused top 30 keeps it affordable, though at about 2.5 s per query on a small CPU it is still the slowest step, and the first thing to tune for a latency target.
- **Chunks carry their context.** Every chunk is indexed as `PEP 572: Assignment Expressions > Rationale` plus its text. A paragraph from deep in a PEP often never names the feature it is about, so without the header it can't be found.
- **Citations are checked, not trusted.** The model must answer in JSON with `[n]` markers, and every marker is checked against the passages that were actually sent. Invalid ones are removed and counted (an eval metric), and an answer with no valid citation counts as "not found". Free models don't offer built-in citation APIs, so this check is what keeps the source list honest.
- **Declining is a feature.** The prompt tells the model to answer only from the passages, and the eval includes 10 questions with no answer in the PEPs, so "makes things up when retrieval fails" shows up as a number, not an anecdote.
- **Retrieval evals need no API key.** Retrieval is scored by whether a correct PEP comes back, so it runs free in CI on every change. Answer quality needs an LLM judge and an API key, so that run is manual. The two are decoupled: retrieval results are saved per question and the answer eval can replay them, so changing the prompt or the model doesn't need the search models at all.
- **BM25 written by hand.** It is about 50 lines of numpy, easy to test, and has no extra dependency. The tokenizer drops punctuation, which is why BM25 misses `:=` questions: a documented weakness that hybrid search covers.
- **Free by design, with a provider interface.** Embeddings and the reranker run locally (ONNX on CPU). Answers come from the Gemini free tier or a local Ollama model, behind one small `LLM` interface with JSON schema output, so adding another provider is one class. `gemini-3.5-flash-lite` is the default because on the free tier it answers in about a second; `gemini-3.8-flash` is stronger but often takes over a minute and allows only 20 free requests a day. The judge is `gemma-4-31b-it`, an open model served free on the same API: a different model family from the answerer (less self-preference) with a higher daily limit. The Gemini client retries with backoff on rate limits and overload errors.
- **Token tracking.** Every model call is recorded with [llmbudget](https://github.com/reubennf/llmbudget) (my own small library). On free models the cost is $0, so it reports tokens per model and per step (answer vs judge); with paid prices in `prices.json` the same code reports dollars and can enforce a spending limit.
- **Swappable parts.** Embedder, reranker and LLM sit behind small interfaces, so the tests run offline in a second with fakes, and changing the embedding model is a setting.

## Known limits

- The eval set is small (71 questions) and written by one person, so differences of a few points between modes are within noise.
- PEPs describe proposals, not always current Python. The prompt asks the model to flag Rejected, Withdrawn and Draft PEPs, but a question about current behavior can still get an answer about an old proposal.
- The embedded Qdrant store allows one process at a time. For more than one server process, run Qdrant as a server and set `ASKPEPS_QDRANT_URL`.
- One LLM judge grades everything, and judges make mistakes. I read the failures it flagged and they hold up, but the passing grades were not all checked by hand.
- Free tier limits are set by Google and change; a full answer eval makes about 130 calls. If you hit a daily limit, rerun the next day and it resumes where it stopped.
- No conversation memory: each question is answered on its own.

## Deploy your own demo

The [deploy workflow](.github/workflows/deploy-space.yml) pushes the app to a free Hugging Face Docker Space on every change to `main`. The Space builds the image, index included (about 30 minutes the first time), and serves the web page on port 8000.

1. Create a Hugging Face account and a write token at huggingface.co/settings/tokens.
2. In the GitHub repo, add the secret `HF_TOKEN` (and `GEMINI_API_KEY`, which the workflow copies to the Space as a secret). The Space name defaults to `<your GitHub user>/askpeps`; set the repo variable `HF_SPACE` to change it.
3. Run the workflow, or push to `main`.

A public demo spends your free Gemini quota, so `/ask` is capped per visitor (`ASKPEPS_ASK_PER_MINUTE`, default 6 in the image) and per day (`ASKPEPS_ASK_PER_DAY`, default 500). `/search` and the results page have no cap and need no key.

## Development

```bash
uv sync
uv run pytest          # 66 tests, offline (fake models), with coverage
uv run ruff check . && uv run ruff format --check .
uv run mypy            # strict
```

## License

Code: MIT. The PEPs are placed in the public domain or under CC0-1.0 by their authors; they are downloaded at build time and not stored in this repository.
