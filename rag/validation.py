"""Validate evidence and dependency data at application boundaries."""

from math import isfinite
from numbers import Real
from pathlib import PurePosixPath, PureWindowsPath
from unicodedata import category

from .contracts import Chunk, ServiceError


def has_visible_text(value: object) -> bool:
    """Reject empty and control-only or formatting-only strings."""
    return isinstance(value, str) and any(
        not char.isspace() and category(char) not in {"Cc", "Cf", "Cs"} for char in value
    )


def valid_text(value: object) -> bool:
    """Require visible, encodable text without non-whitespace control characters."""
    return isinstance(value, str) and has_visible_text(value) and not any(
        category(char) == "Cs" or (category(char) == "Cc" and char not in "\t\r\n")
        for char in value
    )


def relative_source_path(value: object) -> bool:
    if not valid_text(value) or any(char in value for char in "\t\r\n"):
        return False
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    return (
        bool(posix.parts) and not posix.is_absolute() and not windows.anchor
        and ".." not in posix.parts and ".." not in windows.parts
    )


def finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def validate_chunk(chunk: Chunk) -> None:
    """Validate source metadata and Unicode offsets before use in a prompt or index."""
    if not isinstance(chunk, Chunk):
        raise ServiceError("Expected a Chunk")
    if not all(valid_text(field) for field in (
        chunk.chunk_id, chunk.doc_id, chunk.title, chunk.section, chunk.text
    )):
        raise ServiceError("Chunk contains invalid text or metadata")
    if not relative_source_path(chunk.path):
        raise ServiceError("Chunk source path must be relative to the corpus")
    if (
        type(chunk.start) is not int or type(chunk.end) is not int
        or not 0 <= chunk.start < chunk.end or chunk.end - chunk.start != len(chunk.text)
    ):
        raise ServiceError("Chunk offsets do not match the source text length")
