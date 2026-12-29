"""Record the retrieval and answer results for a frozen JSONL evaluation set."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .bootstrap import create_service, load_settings
from .contracts import Assistant, Hit, Retriever, ServiceError, Settings
from .service import RagService, prepare_hits


class RecordingRetriever:
    """Record this evaluation's results without changing the application's service."""
    def __init__(self, delegate: Retriever, cfg: Settings):
        self.delegate = delegate
        self.cfg = cfg
        self.hits: list[Hit] = []

    def retrieve(self, question: str) -> list[Hit]:
        self.hits = []
        hits = prepare_hits(self.cfg, self.delegate.retrieve(question))
        self.hits = list(hits)
        return hits


_COLUMNS = (
    "id", "question", "answerable", "expected_sections", "required_facts", "author",
    "status", "retrieved_ids", "retrieved_sections", "all_sections_retrieved",
    "answer", "source_ids", "elapsed_ms", "correct_abstention",
    "embed_model", "chat_model", "min_score", "top_k", "answer_correct", "sources_supported",
)


def _read_cases(path: Path) -> list[dict]:
    cases: list[dict] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict):
                raise ValueError("expected a JSON object")
            for field in ("id", "question", "author"):
                if not isinstance(case.get(field), str) or not case[field].strip():
                    raise ValueError(f"invalid {field}")
            if case["id"] in seen:
                raise ValueError("duplicate ID")
            if type(case.get("answerable")) is not bool:
                raise ValueError("answerable must be a Boolean")
            sections = case.get("expected_sections")
            facts = case.get("required_facts")
            if not isinstance(sections, list) or any(
                not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(part, str) or not part.strip() for part in pair)
                for pair in sections
            ):
                raise ValueError("expected_sections must contain [document ID, section] pairs")
            if not isinstance(facts, list) or any(not isinstance(fact, str) or not fact.strip() for fact in facts):
                raise ValueError("required_facts must be a list of text strings")
            if case["answerable"] and (not sections or not facts):
                raise ValueError("answerable cases require both sections and facts")
            if not case["answerable"] and (sections or facts):
                raise ValueError("unanswerable cases must have empty expectations")
            seen.add(case["id"])
            cases.append(case)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}, line {number}: {exc}") from exc
    if not cases:
        raise ValueError("Evaluation set is empty")
    return cases


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _spreadsheet_safe(value: object) -> object:
    """Prevent user/model text from being evaluated as a spreadsheet formula."""
    if isinstance(value, str) and (
        value.startswith(("\t", "\r", "\n"))
        or value.lstrip().startswith(("=", "+", "-", "@"))
    ):
        return "'" + value
    return value


def run_eval(service: Assistant, cases: Path, output: Path) -> int:
    """Write one CSV row per case and return the number of rows.

    A generic Assistant may be evaluated, but retrieval coverage is left blank
    unless its underlying retriever is accessible via RagService.
    """
    if cases.resolve() == output.resolve():
        raise ValueError("Evaluation input and output must be different files")
    records = _read_cases(cases)
    recorder = None
    cfg = None
    if isinstance(service, RagService):
        cfg = service.cfg
        recorder = RecordingRetriever(service.retriever, cfg)
        service = RagService(cfg, recorder, service.generator)

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS)
            writer.writeheader()
            for case in records:
                if recorder is not None:
                    recorder.hits = []
                result = service.ask(case["question"])
                hits = recorder.hits if recorder is not None else []
                sections = {(hit.chunk.doc_id, hit.chunk.section) for hit in hits}
                coverage = ""
                if recorder is not None and case["answerable"]:
                    coverage = set(map(tuple, case["expected_sections"])) <= sections
                row = {
                    key: case[key] for key in ("id", "question", "answerable", "author")
                }
                row.update(
                    expected_sections=_json(case["expected_sections"]),
                    required_facts=_json(case["required_facts"]),
                    status=result.status,
                    retrieved_ids=_json([hit.chunk.chunk_id for hit in hits]) if recorder is not None else "",
                    retrieved_sections=_json(sorted(sections)) if recorder is not None else "",
                    all_sections_retrieved=coverage,
                    answer=result.answer,
                    source_ids=_json([hit.chunk.chunk_id for hit in result.sources]),
                    elapsed_ms=result.elapsed_ms,
                    correct_abstention=(result.status == "no_evidence") if not case["answerable"] else "",
                    embed_model=cfg.embed_model if cfg else "",
                    chat_model=cfg.chat_model if cfg else "",
                    min_score=cfg.min_score if cfg else "",
                    top_k=cfg.top_k if cfg else "",
                    # These require human review of factual accuracy and evidence.
                    answer_correct="",
                    sources_supported="",
                )
                writer.writerow({key: _spreadsheet_safe(value) for key, value in row.items()})
        temp_path.replace(output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("eval/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.csv"))
    args = parser.parse_args()
    try:
        count = run_eval(create_service(load_settings()), args.cases, args.output)
    except (ServiceError, OSError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Recorded {count} evaluation cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
