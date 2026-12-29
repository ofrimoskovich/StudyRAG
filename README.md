# StudyRAG

StudyRAG is a local-first, Hebrew-capable retrieval-augmented generation (RAG)
application for students studying information retrieval. The app retrieves passages
from a team-authored knowledge corpus, generates an answer using those passages,
and returns the cited passages alongside the answer.

This repository is under development. The shared contracts and orchestration
layer can be tested independently. Full operation requires the team modules and
knowledge corpus described below.

## Team responsibilities

| Branch | Responsibility | Main files |
| --- | --- | --- |
| ofri | Shared contracts, orchestration, configuration, build and evaluation | `rag/contracts.py`, `rag/service.py`, `rag/bootstrap.py`, `rag/build.py`, `rag/evaluate.py` |
| magi | Corpus and chunking | `data/knowledge/`, `data/manifest.json`, `rag/ingest.py` |
| roni | Local embeddings, Chroma, retrieval and calibration | `rag/encoder.py`, `rag/index.py`, `rag/retrieval.py`, `rag/calibrate.py` |
| meitar | Local answer generation and citation validation | `rag/generation.py`, `rag/prompts.py` |
| noa | Streamlit UI and demo | `app.py`, `ui/` |

Each contributor works on their branch and submits a pull request to `main`.
Keep `rag/contracts.py` unchanged unless all affected contributors agree.

## Run locally

After integration, use Python 3.11 (recommended) and install Ollama from its
official distribution. Start the local Ollama server before running the
application. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull bge-m3
ollama pull qwen2.5:7b
python -m rag.build --root data/knowledge
python -m rag.calibrate
```

On Windows PowerShell, activate the environment with
`.venv\Scripts\Activate.ps1`. The calibration step is owned by Roni and
should provide the threshold measured on the development cases. Set that
numeric value as the environment variable `MIN_SCORE` before serving.
Use the same model tag for indexing and querying, and rebuild the index if
the source corpus, chunking settings or embedding model change.

```bash
export MIN_SCORE="calibrated_numeric_value"
python -m pytest -q
python -m streamlit run app.py
```

Replace the placeholder with the measured value. In PowerShell, set it using
`$env:MIN_SCORE = "the measured value"` with the actual number.

### Configuration

Environment variables are optional unless otherwise indicated. The settings are
read by `rag.bootstrap.load_settings()`.

| Variable | Default |
| --- | --- |
| EMBED_MODEL | bge-m3 |
| CHAT_MODEL | qwen2.5:7b |
| OLLAMA_BASE_URL | http://127.0.0.1:11434 |
| DB_PATH | var/index |
| MAX_CHARS | 900 |
| CHUNK_OVERLAP | 120 |
| TOP_K | 5 |
| MIN_SCORE | Unset until calibrated; required for serving |
| TIMEOUT_S | 90 |
| MAX_QUESTION | 500 |

Only the team's local or controlled-cloud model and vector services should be
used for the assignment. Never commit credentials, private course materials,
downloaded model weights or a local vector database.

## Integration contract

`RagService.ask(question)` returns a `Result` in all expected service
outcomes. Calling code should render its status and user-facing message.

| Status | Meaning |
| --- | --- |
| ok | A nonempty answer with one or more resolved sources |
| no_evidence | No retrieved evidence or the generator explicitly abstained |
| invalid | The question is empty or exceeds the configured limit |
| unavailable | A dependency failed or a generated draft could not be trusted structurally |

If initializing the service raises `ServiceError` (for example when the index
or model configuration is missing), the UI should display a friendly
unavailable message rather than expose the exception.

The service validates retrieval metadata, enforces the calibrated cutoff and
top-k limit, then resolves citation IDs only against the eligible evidence from
the current request. Citation IDs alone do not prove factual correctness, which must be evaluated
against the underlying passages. Generation is responsible for validating the
inline citation syntax. Index replacement and stale-index detection are
responsibilities of the index implementation.

The build command loads and chunks the corpus, verifies every chunk against
its originating document and character offsets, validates the complete embedding
batch, and calls `Index.replace` once. The index version is a SHA-256
fingerprint of the model tag, chunk settings, passage text and source metadata.
Record the actual Ollama model digests used for the experiment in the final
evaluation notes, since model tags can change.

## Verification

Run the independent tests even while other team modules are still in progress.

```bash
python -m unittest discover -s tests -v
# With pytest installed:
python -m pytest -q
```

The offline pipeline test exercises the real application orchestration from
building an index through evaluation using deterministic dependency doubles.
It verifies wiring and error handling; it does not measure model quality.

The end-to-end test is opt-in because it uses the real model and database.
After the remaining components have been merged and the models downloaded, run:

```bash
STUDYRAG_RUN_E2E=1 python -m pytest -q tests/test_e2e.py
```

The integration test uses a temporary corpus and database, so it does not
overwrite the actual index.

## Evaluation

Magi combines each contributor's question proposals into `eval/dev.jsonl`
(calibration only) and `eval/test.jsonl` (held-out testing). Reconcile document
IDs and section titles with the final corpus before freezing the cases.

After calibration and a successful real-model integration test, run:

```bash
python -m rag.evaluate --cases eval/test.jsonl --output eval/results.csv
```

The results preserve retrieved IDs, retrieved sections, source IDs, answer,
status, latency, coverage and abstention. The evaluator leaves correctness and
source-support columns blank for human review. Technical failures are not
counted as correct abstentions. Record the final active index version, model
digests, environment and frozen corpus commit alongside the results. The
evaluation script does not perform calibration on held-out questions. To keep
the CSV safe to open in a spreadsheet, potentially formula-like text is escaped
with a leading apostrophe.

## Current status

The orchestration layer has been implemented and tested with simulated team
dependencies. The full app and real-model evaluation will be verified after
integration. No measured RAG accuracy or latency claims are made yet.
