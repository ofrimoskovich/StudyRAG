"""Exercise the actual build, wiring, service and evaluator with deterministic doubles."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from rag.bootstrap import create_service
from rag.build import build_index
from rag.contracts import Chunk, Document, Draft, Hit, ServiceError, Settings
from rag.evaluate import run_eval


class OfflinePipelineTests(unittest.TestCase):
    def test_build_to_answer_to_evaluation_via_shared_interfaces(self):
        # Keep the test doubles scoped to this test; no team implementation or
        # external model is required or substituted in production.
        saved_indexes = {}

        class FakeLoader:
            def __init__(self, root):
                self.root = root

            def load(self):
                return [
                    Document(path.stem, path.stem, path.name, path.read_text(encoding="utf-8"))
                    for path in sorted(self.root.glob("*.md"))
                ]

        class FakeChunker:
            def __init__(self, max_chars, overlap):
                self.max_chars, self.overlap = max_chars, overlap

            def split_all(self, docs):
                return [Chunk(doc.doc_id + "-0-" + str(len(doc.text)), doc.doc_id,
                              doc.title, doc.path, "Definition", 0, len(doc.text), doc.text)
                        for doc in docs]

        class FakeEncoder:
            def __init__(self, cfg):
                self.cfg = cfg

            def encode(self, texts):
                return [(1., 0.) if "Precision" in text else (0., 1.) for text in texts]

        class FakeIndex:
            def __init__(self, cfg):
                self.path = cfg.db_path

            def replace(self, chunks, vectors, version):
                saved_indexes[self.path] = (chunks, vectors, version)

            def search(self, vector, k):
                if self.path not in saved_indexes:
                    raise ServiceError("index unavailable")
                chunks, vectors, _ = saved_indexes[self.path]
                return [Hit(chunk, 1. if item == vector and chunk.doc_id == "metrics" else 0.)
                        for chunk, item in zip(chunks, vectors)][:k]

        class FakeRetriever:
            def __init__(self, cfg, encoder, index):
                self.cfg, self.encoder, self.index = cfg, encoder, index

            def retrieve(self, question):
                # The doubles deliberately leave threshold filtering to the
                # actual service so the application boundary is exercised.
                return self.index.search(self.encoder.encode([question])[0], self.cfg.top_k)

        class FakeGenerator:
            def __init__(self, cfg):
                self.cfg = cfg

            def generate(self, question, hits):
                chunk = hits[0].chunk
                return Draft(f"{chunk.text} [{chunk.chunk_id}]", (chunk.chunk_id,))

        replacements = {
            "ingest": {"CorpusLoader": FakeLoader, "Chunker": FakeChunker},
            "encoder": {"OllamaEncoder": FakeEncoder},
            "index": {"ChromaIndex": FakeIndex},
            "retrieval": {"VectorRetriever": FakeRetriever},
            "generation": {"OllamaGenerator": FakeGenerator},
        }
        modules = {}
        for name, attrs in replacements.items():
            module = ModuleType(f"rag.{name}")
            vars(module).update(attrs)
            modules[module.__name__] = module

        with TemporaryDirectory() as temp, patch.dict(sys.modules, modules):
            root = Path(temp)
            knowledge = root / "knowledge"
            knowledge.mkdir()
            text = "Precision הוא היחס בין מסמכים רלוונטיים שהוחזרו לכל המסמכים שהוחזרו."
            (knowledge / "metrics.md").write_text(text, encoding="utf-8")
            cfg = Settings(db_path=str(root / "index"), min_score=.8)

            self.assertEqual(build_index(cfg, knowledge), 1)
            service = create_service(cfg)
            result = service.ask("מהו Precision?")
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.sources[0].chunk.text, text)

            unsupported = service.ask("מתי הבחינה?")
            self.assertEqual(unsupported.status, "no_evidence")
            self.assertEqual(unsupported.sources, ())

            cases = root / "cases.jsonl"
            cases.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in (
                {"id": "T1", "question": "מהו Precision?", "answerable": True,
                 "expected_sections": [["metrics", "Definition"]], "required_facts": [text], "author": "Ofri"},
                {"id": "T2", "question": "מתי הבחינה?", "answerable": False,
                 "expected_sections": [], "required_facts": [], "author": "Ofri"},
            )), encoding="utf-8")
            output = root / "results.csv"
            self.assertEqual(run_eval(service, cases, output), 2)
            with output.open(newline="", encoding="utf-8") as handle:
                first, second = csv.DictReader(handle)
            self.assertEqual(first["all_sections_retrieved"], "True")
            self.assertEqual(second["correct_abstention"], "True")

            missing = create_service(replace(cfg, db_path=str(root / "missing")))
            self.assertEqual(missing.ask("Precision").status, "unavailable")
