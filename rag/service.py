"""Coordinate a single RAG request using the shared contracts."""

import logging
from time import monotonic_ns

from .contracts import Draft, Generator, Hit, Result, Retriever, ServiceError, Settings, Status

from .validation import finite_number, has_visible_text, valid_text, validate_chunk

logger = logging.getLogger(__name__)

NO_EVIDENCE = "לא מצאתי מספיק מידע במאגר. נסי לשאול על אחד מנושאי הקורס."
UNAVAILABLE = "השירות אינו זמין כרגע. נסי שוב בעוד רגע."


def validate_question(raw: str, limit: int) -> str:
    """Return trimmed input, or raise ValueError before any model call."""
    if not isinstance(raw, str):
        raise ValueError("יש להזין שאלה כטקסט.")
    question = raw.strip()
    if not has_visible_text(question):
        raise ValueError("יש להזין שאלה.")
    if not valid_text(question):
        raise ValueError("השאלה מכילה תווים לא תקינים.")
    if len(question) > limit:
        raise ValueError(f"השאלה מוגבלת ל-{limit} תווים.")
    return question


def _validated_hits(hits: list[Hit]) -> list[Hit]:
    """Validate and deduplicate hits; conflicting source identities are errors."""
    if not isinstance(hits, list):
        raise ServiceError("Retriever must return a list of hits")
    available: dict[str, Hit] = {}
    for hit in hits:
        if not isinstance(hit, Hit) or not finite_number(hit.score):
            raise ServiceError("Retriever returned an invalid hit or similarity")
        # Tolerate small floating-point rounding errors at cosine boundaries.
        if not -1.000001 <= hit.score <= 1.000001:
            raise ServiceError("Similarity is outside the cosine range")
        validate_chunk(hit.chunk)
        chunk_id = hit.chunk.chunk_id
        if chunk_id in available and available[chunk_id] != hit:
            raise ServiceError("Conflicting hits for one chunk ID")
        available[chunk_id] = hit
    return list(available.values())


def prepare_hits(cfg: Settings, hits: list[Hit]) -> list[Hit]:
    """Enforce the retrieval limit and threshold before passing evidence to generation."""
    checked = _validated_hits(hits)
    eligible = [
        hit for hit in checked
        if cfg.min_score is None or hit.score >= cfg.min_score
    ]
    return sorted(eligible, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:cfg.top_k]


def resolve_sources(ids: tuple[str, ...], hits: list[Hit]) -> tuple[Hit, ...]:
    """Resolve only this request's hits, in citation order, without duplicates."""
    available = {hit.chunk.chunk_id: hit for hit in _validated_hits(hits)}
    if not isinstance(ids, tuple):
        raise ServiceError("Citation IDs must be a tuple")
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

        stage = "retrieval"
        try:
            hits = prepare_hits(self.cfg, self.retriever.retrieve(cleaned))
            if not hits:
                return finish("no_evidence", NO_EVIDENCE)

            stage = "generation"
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
            if not valid_text(answer) or not draft.source_ids:
                raise ServiceError("A non-empty answer requires cited sources")

            sources = resolve_sources(draft.source_ids, hits)
            return finish("ok", answer, sources)
        except (ServiceError, OSError) as exc:
            # Log only the stage and exception type, never question, source or raw model text.
            logger.debug("StudyRAG request failed during %s (%s)", stage, type(exc).__name__)
            return finish("unavailable", UNAVAILABLE)
