"""Build a complete, versioned index from the team's knowledge corpus."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from .bootstrap import create_index_components, create_ingest_components, load_settings
from .contracts import Chunk, Document, ServiceError, Settings, Vector
from .validation import finite_number, relative_source_path, valid_text, validate_chunk


def index_version(cfg: Settings, chunks: list[Chunk]) -> str:
    """Fingerprint source text, metadata, embedding model and chunk settings."""
    payload = {
        "schema": 1,
        "embed_model": cfg.embed_model,
        "max_chars": cfg.max_chars,
        "overlap": cfg.overlap,
        "chunks": sorted((asdict(chunk) for chunk in chunks), key=lambda item: item["chunk_id"]),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def _validate_documents(documents: list[Document]) -> dict[str, Document]:
    if not isinstance(documents, list) or not documents:
        raise ServiceError("Cannot build an index from an empty or malformed corpus")
    by_id = {}
    for doc in documents:
        if not isinstance(doc, Document) or not all(
            valid_text(field) for field in (doc.doc_id, doc.title, doc.text)
        ) or not relative_source_path(doc.path):
            raise ServiceError("Document has invalid text or source metadata")
        if doc.doc_id in by_id:
            raise ServiceError("Corpus contains duplicate document IDs")
        by_id[doc.doc_id] = doc
    return by_id


def _validate_chunks(cfg: Settings, by_id: dict[str, Document], chunks: list[Chunk]) -> None:
    if not isinstance(chunks, list) or not chunks:
        raise ServiceError("Corpus must yield non-empty chunks")
    seen_ids, covered_docs = set(), set()
    for chunk in chunks:
        validate_chunk(chunk)
        if chunk.chunk_id in seen_ids:
            raise ServiceError("Corpus contains duplicate chunk IDs")
        doc = by_id.get(chunk.doc_id)
        if (doc is None or chunk.title != doc.title or chunk.path != doc.path
                or chunk.end > len(doc.text) or doc.text[chunk.start:chunk.end] != chunk.text):
            raise ServiceError("Chunk does not match the stated document and source offsets")
        if len(chunk.text) > cfg.max_chars:
            raise ServiceError("Chunk exceeds the configured size")
        seen_ids.add(chunk.chunk_id)
        covered_docs.add(chunk.doc_id)
    if covered_docs != by_id.keys():
        raise ServiceError("At least one document produced no chunks")


def _validate_vectors(vectors: list[Vector], expected_count: int) -> None:
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise ServiceError("Embedding count does not match the number of chunks")
    first = vectors[0] if vectors else ()
    if not isinstance(first, (tuple, list)) or not first:
        raise ServiceError("Encoder returned empty or malformed vectors")
    dimensions = len(first)
    for vector in vectors:
        if (
            not isinstance(vector, (tuple, list)) or len(vector) != dimensions
            or not all(finite_number(value) for value in vector) or not any(vector)
        ):
            raise ServiceError("Encoder returned an inconsistent, non-finite or zero vector")


def build_index(cfg: Settings, root: Path) -> int:
    """Validate the whole corpus before replacing the active index."""
    loader, chunker = create_ingest_components(cfg, root)
    try:
        documents = loader.load()
        by_id = _validate_documents(documents)
        chunks = chunker.split_all(documents)
        _validate_chunks(cfg, by_id, chunks)
        version = index_version(cfg, chunks)
        encoder, index = create_index_components(cfg)
        vectors = encoder.encode([chunk.text for chunk in chunks])
        _validate_vectors(vectors, len(chunks))
        # Index.replace is responsible for atomic replacement and preserving old data on failure.
        index.replace(chunks, vectors, version)
        return len(chunks)
    except (ValueError, OSError) as exc:
        raise ServiceError("Index build failed; check the source corpus and model") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/knowledge"))
    args = parser.parse_args()
    try:
        count = build_index(load_settings(), args.root)
    except ServiceError as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {count} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
