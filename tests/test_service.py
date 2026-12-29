import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from rag.contracts import Chunk, Draft, Hit, ServiceError, Settings
from rag.service import NO_EVIDENCE, UNAVAILABLE, RagService, resolve_sources, validate_question


def hit(chunk_id="a", score=0.9):
    text = "Precision is the fraction of retrieved documents that are relevant."
    return Hit(Chunk(chunk_id, "metrics", "Metrics", "metrics.md",
                     "Precision", 0, len(text), text), score)


class RagServiceTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Mock()
        self.generator = Mock()
        self.service = RagService(Settings(), self.retriever, self.generator)
        self.a, self.b = hit("a"), hit("b")
        self.retriever.retrieve.return_value = [self.a, self.b]
        self.generator.generate.return_value = Draft("תשובה [a]", ("a",))

    def test_trimmed_input(self):
        result = self.service.ask(" \nשאלה\t ")
        self.retriever.retrieve.assert_called_once_with("שאלה")
        self.generator.generate.assert_called_once_with("שאלה", [self.a, self.b])
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.sources, (self.a,))

    def test_invalid_before_model_call(self):
        for value in ("", " \t\n ", "\u200b\ufeff", None, 123, "א" * 501):
            with self.subTest(value=value):
                result = self.service.ask(value)
                self.assertEqual(result.status, "invalid")
                self.assertEqual(result.sources, ())
                self.assertGreaterEqual(result.elapsed_ms, 0)
        self.retriever.retrieve.assert_not_called()
        self.generator.generate.assert_not_called()

    def test_exact_character_boundary_after_trim(self):
        result = self.service.ask(" " + "א" * 500 + " ")
        self.assertEqual(result.status, "ok")
        self.retriever.retrieve.assert_called_once_with("א" * 500)

    def test_uses_configured_limit(self):
        self.service.cfg = replace(self.service.cfg, max_question=2)
        self.assertEqual(self.service.ask("abc").status, "invalid")

    def test_no_evidence_skips_generation(self):
        self.retriever.retrieve.return_value = []
        result = self.service.ask("שאלה")
        self.assertEqual((result.status, result.answer, result.sources), ("no_evidence", NO_EVIDENCE, ()))
        self.generator.generate.assert_not_called()

    def test_empty_draft_means_abstention(self):
        self.generator.generate.return_value = Draft("  ", ())
        self.assertEqual(self.service.ask("שאלה").status, "no_evidence")

    def test_source_order_and_deduplication(self):
        self.generator.generate.return_value = Draft("  תשובה [b] [a] [b]  ", ("b", "a", "b"))
        result = self.service.ask("שאלה")
        self.assertEqual(result.answer, "תשובה [b] [a] [b]")
        self.assertEqual(result.sources, (self.b, self.a))

    def test_unknown_source_is_unavailable(self):
        self.generator.generate.return_value = Draft("תשובה", ("a", "foreign"))
        result = self.service.ask("שאלה")
        self.assertEqual((result.status, result.answer, result.sources), ("unavailable", UNAVAILABLE, ()))

    def test_nonempty_answer_requires_citations(self):
        self.generator.generate.return_value = Draft("תשובה", ())
        self.assertEqual(self.service.ask("שאלה").status, "unavailable")

    def test_empty_answer_cannot_cite_sources(self):
        self.generator.generate.return_value = Draft("", ("a",))
        self.assertEqual(self.service.ask("שאלה").status, "unavailable")

    def test_retrieval_failure_does_not_generate(self):
        self.retriever.retrieve.side_effect = ServiceError("private /tmp/secret")
        result = self.service.ask("שאלה")
        self.assertEqual(result.status, "unavailable")
        self.assertNotIn("private", result.answer)
        self.generator.generate.assert_not_called()

    def test_generation_failure(self):
        self.generator.generate.side_effect = ServiceError("server down")
        self.assertEqual(self.service.ask("שאלה").status, "unavailable")

    def test_no_previous_result_leaks(self):
        self.retriever.retrieve.side_effect = [[self.a], [self.b], []]
        self.generator.generate.side_effect = [Draft("first", ("a",)), Draft("old citation", ("a",))]
        first, second, third = (self.service.ask(q) for q in ("one", "two", "three"))
        self.assertEqual(first.sources, (self.a,))
        self.assertEqual((second.status, second.sources), ("unavailable", ()))
        self.assertEqual((third.status, third.sources), ("no_evidence", ()))

    def test_generator_cannot_add_its_own_evidence(self):
        def mutate(_question, hits):
            hits.append(hit("invented"))
            return Draft("answer", ("invented",))
        self.generator.generate.side_effect = mutate
        self.assertEqual(self.service.ask("q").status, "unavailable")

    def test_nonfinite_score_or_invalid_hit_type(self):
        for invalid in ([hit(score=float("nan"))], [hit(score="bad")], ["bad"]):
            self.retriever.retrieve.return_value = invalid
            self.assertEqual(self.service.ask("q").status, "unavailable")
        self.generator.generate.assert_not_called()

    def test_malformed_draft_is_not_success(self):
        for draft in (None, Draft("answer", ["a"]), Draft(None, ("a",))):
            self.generator.generate.return_value = draft
            self.assertEqual(self.service.ask("q").status, "unavailable")

    def test_latency_is_reported_in_milliseconds(self):
        with patch("rag.service.monotonic_ns", side_effect=[100_000_000, 124_999_999]):
            self.assertEqual(self.service.ask("q").elapsed_ms, 24)

    def test_duplicate_conflicting_hits_are_rejected(self):
        with self.assertRaises(ServiceError):
            resolve_sources(("a",), [hit("a", .9), hit("a", .8)])

    def test_standalone_input_validator(self):
        self.assertEqual(validate_question("   שלום  ", 4), "שלום")
        with self.assertRaises(ValueError):
            validate_question("שלומך", 4)
