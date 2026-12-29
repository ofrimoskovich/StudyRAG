"""StudyRAG shared data and ports. Place in rag/contracts.py. Python 3.11+."""
from dataclasses import dataclass
from typing import Literal, Protocol

# "All offsets use Unicode code points, exclusive end."
Vector = tuple[float, ...]
Status = Literal["ok", "no_evidence", "invalid", "unavailable"]

@dataclass(frozen=True)
class Settings:
    embed_model: str = "bge-m3"
    chat_model: str = "qwen2.5:7b"
    base_url: str = "http://127.0.0.1:11434"
    db_path: str = "var/index"
    max_chars: int = 900
    overlap: int = 120
    top_k: int = 5
    min_score: float | None = None  # calibrate before serving
    timeout_s: int = 90
    max_question: int = 500

@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    path: str
    text: str

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    path: str
    section: str
    start: int
    end: int
    text: str

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

@dataclass(frozen=True)
class Draft:
    answer: str
    source_ids: tuple[str, ...]

@dataclass(frozen=True)
class Result:
    status: Status
    answer: str
    sources: tuple[Hit, ...] = ()
    elapsed_ms: int = 0

class ServiceError(RuntimeError):
    """Dependency, index, or model output failure. Keep details out of UI."""

class Encoder(Protocol):
    def encode(self, texts: list[str]) -> list[Vector]: ...

class Index(Protocol):
    def replace(self, chunks: list[Chunk], vectors: list[Vector],
                version: str) -> None: ...
    def search(self, vector: Vector, k: int) -> list[Hit]: ...

class Retriever(Protocol):
    def retrieve(self, question: str) -> list[Hit]: ...

class Generator(Protocol):
    def generate(self, question: str, hits: list[Hit]) -> Draft: ...

class Assistant(Protocol):
    def ask(self, question: str) -> Result: ...
