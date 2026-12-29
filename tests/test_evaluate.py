import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from rag.contracts import Chunk, Draft, Hit, Result, ServiceError, Settings
from rag.evaluate import run_eval
from rag.service import RagService


def case(case_id, answerable=True):
    return dict(id=case_id, question="שאלה " + case_id, answerable=answerable,
                expected_sections=[["d", "Intro"]] if answerable else [],
                required_facts=["fact"] if answerable else [], author="Ofri")


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.cases = Path(root.name) / "cases.jsonl"
        self.output = Path(root.name) / "results.csv"
        self.a = Hit(Chunk("a", "d", "Title", "d.md", "Intro", 0, 4, "fact"), .9)
        self.b = Hit(Chunk("b", "d", "Title", "d.md", "Other", 5, 8, "etc"), .7)
        self.retriever, self.generator = Mock(), Mock()
        self.service = RagService(Settings(min_score=.3), self.retriever, self.generator)
        self.generator.generate.return_value = Draft("fact [a]", ("a",))

    def write_cases(self, *cases):
        self.cases.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases), encoding="utf-8")

    def rows(self):
        with self.output.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_records_all_retrieved_ids_and_only_cited_sources(self):
        self.write_cases(case("a"), case("b", False), case("c", False))
        self.retriever.retrieve.side_effect = [[self.a, self.b], [], ServiceError("offline")]
        self.assertEqual(run_eval(self.service, self.cases, self.output), 3)
        first, second, third = self.rows()
        self.assertEqual(json.loads(first["retrieved_ids"]), ["a", "b"])
        self.assertEqual(json.loads(first["source_ids"]), ["a"])
        self.assertEqual(first["all_sections_retrieved"], "True")
        self.assertEqual(first["answer_correct"], "")
        self.assertEqual(second["retrieved_ids"], "[]")
        self.assertEqual(second["correct_abstention"], "True")
        self.assertEqual(third["status"], "unavailable")
        self.assertEqual(third["correct_abstention"], "False")
        self.assertIs(self.service.retriever, self.retriever)

    def test_missing_expected_section_is_a_retrieval_failure(self):
        self.write_cases(case("a"))
        self.retriever.retrieve.return_value = [self.b]
        self.generator.generate.return_value = Draft("", ())
        run_eval(self.service, self.cases, self.output)
        self.assertEqual(self.rows()[0]["all_sections_retrieved"], "False")

    def test_generic_assistant_does_not_claim_retrieval_measurement(self):
        self.write_cases(case("a"))
        assistant = Mock()
        assistant.ask.return_value = Result("ok", "fact", (self.a,), 5)
        run_eval(assistant, self.cases, self.output)
        row = self.rows()[0]
        self.assertEqual((row["retrieved_ids"], row["all_sections_retrieved"]), ("", ""))
        self.assertEqual(row["source_ids"], '["a"]')

    def test_invalid_dataset_does_not_overwrite_results(self):
        self.output.write_text("previous", encoding="utf-8")
        for records in ([], [case("a"), case("a")], [dict(case("a"), answerable="true")],
                        [dict(case("a"), expected_sections=[])], [dict(case("b", False), required_facts=["fact"])]):
            self.write_cases(*records)
            with self.assertRaises(ValueError):
                run_eval(self.service, self.cases, self.output)
            self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")
        self.retriever.retrieve.assert_not_called()

    def test_failure_during_eval_preserves_previous_csv(self):
        self.write_cases(case("a"))
        self.output.write_text("previous", encoding="utf-8")
        assistant = Mock()
        assistant.ask.side_effect = RuntimeError("unexpected")
        with self.assertRaises(RuntimeError):
            run_eval(assistant, self.cases, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous")
        self.assertEqual(set(self.output.parent.iterdir()), {self.cases, self.output})

    def test_output_must_not_replace_input(self):
        self.write_cases(case("a"))
        with self.assertRaises(ValueError):
            run_eval(self.service, self.cases, self.cases)

    def test_malformed_retrieval_records_failure_and_continues(self):
        self.write_cases(case("a"), case("b"), case("c"))
        self.retriever.retrieve.side_effect = [[self.a], ["malformed"], [self.a]]
        self.assertEqual(run_eval(self.service, self.cases, self.output), 3)
        rows = self.rows()
        self.assertEqual([row["status"] for row in rows], ["ok", "unavailable", "ok"])
        self.assertEqual(rows[1]["retrieved_ids"], "[]")
        self.assertEqual(rows[1]["all_sections_retrieved"], "False")
        self.assertEqual(rows[1]["source_ids"], "[]")

    def test_coverage_uses_only_evidence_eligible_for_generation(self):
        self.write_cases(case("a"))
        low = Hit(self.a.chunk, .1)
        self.retriever.retrieve.return_value = [low, self.b]
        self.generator.generate.return_value = Draft("etc [b]", ("b",))
        run_eval(self.service, self.cases, self.output)
        row = self.rows()[0]
        self.assertEqual(json.loads(row["retrieved_ids"]), ["b"])
        self.assertEqual(row["all_sections_retrieved"], "False")

    def test_spreadsheet_formula_text_is_escaped(self):
        self.write_cases(dict(case("a"), question="=1+1"))
        assistant = Mock()
        assistant.ask.return_value = Result("ok", "  @SUM(A1:A2)", (self.a,), 1)
        run_eval(assistant, self.cases, self.output)
        row = self.rows()[0]
        self.assertEqual(row["question"], "'=1+1")
        self.assertEqual(row["answer"], "'  @SUM(A1:A2)")
        self.assertEqual(json.loads(row["source_ids"]), ["a"])
