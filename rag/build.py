"""Build a complete, versioned index from the team's knowledge corpus."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

from .bootstrap import create_index_components, create_ingest_components, load_settings
from .contracts import Chunk, ServiceError, Settings, Vector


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


def _validate_vectors(vectors: list[Vector], expected_count: int) -> None:
    if len(vectors) != expected_count:
        raise ServiceError("Embedding count does not match the number of chunks")
    dimensions = len(vectors[0]) if vectors else 0
    if dimensions == 0:
        raise ServiceError("Encoder returned empty vectors")
    for vector in vectors:
        if len(vector) != dimensions or not all(isfinite(value) for value in vector) or not any(vector):
            raise ServiceError("Encoder returned an inconsistent, non-finite or zero vector")


def build_index(cfg: Settings, root: Path) -> int:
    """Validate the whole corpus before replacing the active index."""
    loader, chunker = create_ingest_components(cfg, root)
    try:
        documents = loader.load()
        if not documents:
            raise ServiceError("Cannot build an index from an empty corpus")
        chunks = chunker.split_all(documents)
        if not chunks or any(not chunk.text.strip() for chunk in chunks):
            raise ServiceError("Corpus must yield non-empty chunks")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ServiceError("Corpus contains duplicate chunk IDs")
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
