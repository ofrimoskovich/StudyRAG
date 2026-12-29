"""Opt-in integration test. Requires the team's real modules and local Ollama."""

from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rag.bootstrap import create_service, load_settings
from rag.build import build_index


@unittest.skipUnless(os.getenv("STUDYRAG_RUN_E2E") == "1",
                     "Requires completed team modules and downloaded Ollama models")
class RealModelTests(unittest.TestCase):
    def test_question_to_real_embedding_index_generation_and_source(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "knowledge"
            root.mkdir()
            text = "# Precision\n\n## Definition\n\nPrecision is the fraction of retrieved documents that are relevant.\nIn the course exercise, 7 of 10 retrieved documents are relevant, so precision is 0.7 (70%).\n"
            (root / "metrics.md").write_text(text, encoding="utf-8")
            # -1 deliberately disables the calibrated cutoff for this wiring
            # test with one small document. The real evaluation uses MIN_SCORE.
            cfg = replace(load_settings(), db_path=str(Path(temp) / "index"), min_score=-1)
            self.assertGreater(build_index(cfg, root), 0)
            service = create_service(cfg)
            result = service.ask("מה ערך ה-Precision בתרגיל שבו 7 מתוך 10 מסמכים רלוונטיים?")
            self.assertEqual(result.status, "ok", result.answer)
            self.assertRegex(result.answer, r"(0[.,]7|70\s*%|7\s*/\s*10)")
            self.assertTrue(result.sources)
            for source in result.sources:
                chunk = source.chunk
                self.assertEqual(chunk.doc_id, "metrics")
                self.assertEqual(chunk.text, text[chunk.start:chunk.end])
                self.assertIn(f"[{chunk.chunk_id}]", result.answer)
            unsupported = service.ask("באיזו שעה מתחילה הבחינה בקורס?")
            self.assertEqual(unsupported.status, "no_evidence", unsupported.answer)
            self.assertEqual(unsupported.sources, ())
