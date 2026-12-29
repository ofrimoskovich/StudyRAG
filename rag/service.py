"""Coordinate a single RAG request using the shared contracts."""

from math import isfinite
from time import monotonic_ns
from unicodedata import category

from .contracts import Draft, Generator, Hit, Result, Retriever, ServiceError, Settings, Status

NO_EVIDENCE = "לא מצאתי מספיק מידע במאגר. נסי לשאול על אחד מנושאי הקורס."
UNAVAILABLE = "השירות אינו זמין כרגע. נסי שוב בעוד רגע."


def validate_question(raw: str, limit: int) -> str:
    """Return trimmed input, or raise ValueError before any model call."""
    if not isinstance(raw, str):
        raise ValueError("יש להזין שאלה כטקסט.")
    question = raw.strip()
    if not question or all(ch.isspace() or category(ch) in {"Cf", "Cc"} for ch in question):
        raise ValueError("יש להזין שאלה.")
    if len(question) > limit:
        raise ValueError(f"השאלה מוגבלת ל-{limit} תווים.")
    return question


def resolve_sources(ids: tuple[str, ...], hits: list[Hit]) -> tuple[Hit, ...]:
    """Resolve only this request's hits, in citation order, without duplicates."""
    available: dict[str, Hit] = {}
    for hit in hits:
        if hit.chunk.chunk_id in available and available[hit.chunk.chunk_id] != hit:
            raise ServiceError("Conflicting hits for one chunk ID")
        available[hit.chunk.chunk_id] = hit

    sources: list[Hit] = []
    seen: set[str] = set()
    for source_id in ids:
        if not isinstance(source_id, str) or source_id not in available:
            raise ServiceError("Generator cited an unknown chunk")
        if source_id not in seen:
            sources.append(available[source_id])
            seen.add(source_id)
    return tuple(sources)


class RagService:
    def __init__(self, cfg: Settings, retriever: Retriever, generator: Generator):
        self.cfg = cfg
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str) -> Result:
        started = monotonic_ns()

        def finish(status: Status, answer: str, sources: tuple[Hit, ...] = ()) -> Result:
            return Result(status, answer, sources, (monotonic_ns() - started) // 1_000_000)

        try:
            cleaned = validate_question(question, self.cfg.max_question)
        except ValueError as exc:
            return finish("invalid", str(exc))

        try:
            hits = self.retriever.retrieve(cleaned)
            if not isinstance(hits, list) or any(
                not isinstance(hit, Hit)
                or not isinstance(hit.score, (int, float))
                or not isfinite(hit.score) for hit in hits
            ):
                raise ServiceError("Retriever returned invalid hits")
            if not hits:
                return finish("no_evidence", NO_EVIDENCE)

            draft = self.generator.generate(cleaned, list(hits))
            if (
                not isinstance(draft, Draft)
                or not isinstance(draft.answer, str)
                or not isinstance(draft.source_ids, tuple)
            ):
                raise ServiceError("Generator returned an invalid draft")
            answer = draft.answer.strip()
            if not answer and not draft.source_ids:
                return finish("no_evidence", NO_EVIDENCE)
            if not answer or not draft.source_ids:
                raise ServiceError("A non-empty answer requires cited sources")

            sources = resolve_sources(draft.source_ids, hits)
            return finish("ok", answer, sources)
        except ServiceError:
            # Internal dependency and model errors must not reach the UI.
            return finish("unavailable", UNAVAILABLE)
