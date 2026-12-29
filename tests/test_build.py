from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from rag.build import build_index, index_version
from rag.contracts import Chunk, Document, ServiceError, Settings


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings()
        self.doc = Document("d", "Title", "d.md", "hello world")
        self.chunks = [
            Chunk("a", "d", "Title", "d.md", "intro", 0, 5, "hello"),
            Chunk("b", "d", "Title", "d.md", "intro", 6, 11, "world"),
        ]
        self.loader, self.chunker, self.encoder, self.index = (Mock() for _ in range(4))
        self.loader.load.return_value = [self.doc]
        self.chunker.split_all.return_value = self.chunks
        self.encoder.encode.return_value = [(1., 0.), (0., 1.)]
        p1 = patch("rag.build.create_ingest_components", return_value=(self.loader, self.chunker))
        p2 = patch("rag.build.create_index_components", return_value=(self.encoder, self.index))
        self.ingest = p1.start()
        self.index_components = p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def test_builds_and_replaces_once(self):
        self.assertEqual(build_index(self.cfg, Path("knowledge")), 2)
        self.ingest.assert_called_once_with(self.cfg, Path("knowledge"))
        self.chunker.split_all.assert_called_once_with([self.doc])
        self.encoder.encode.assert_called_once_with(["hello", "world"])
        self.index.replace.assert_called_once_with(
            self.chunks, [(1., 0.), (0., 1.)], index_version(self.cfg, self.chunks))

    def test_version_is_stable_but_changes_for_content_or_index_settings(self):
        version = index_version(self.cfg, self.chunks)
        self.assertEqual(version, index_version(self.cfg, list(reversed(self.chunks))))
        self.assertEqual(version, index_version(replace(self.cfg, min_score=.5), self.chunks))
        self.assertNotEqual(version, index_version(replace(self.cfg, embed_model="next"), self.chunks))
        self.assertNotEqual(version, index_version(replace(self.cfg, overlap=30), self.chunks))
        self.assertNotEqual(version, index_version(self.cfg, [replace(self.chunks[0], text="changed")]))

    def test_empty_document_collection(self):
        self.loader.load.return_value = []
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))
        self.index_components.assert_not_called()

    def test_empty_chunk_collection(self):
        self.chunker.split_all.return_value = []
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))
        self.index.replace.assert_not_called()

    def test_duplicate_ids(self):
        self.chunker.split_all.return_value = [self.chunks[0], self.chunks[0]]
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))
        self.index_components.assert_not_called()

    def test_invalid_vectors_never_replace_existing_index(self):
        for invalid in ([], [(1., 0.)], [(1., 0.), (1.,)], [(1., 0.), (0., 0.)],
                        [(1., 0.), (float("nan"), 1.)], [(), ()], [(1., 0.), (1., float("inf"))]):
            self.encoder.encode.return_value = invalid
            with self.subTest(vectors=invalid), self.assertRaises(ServiceError):
                build_index(self.cfg, Path("knowledge"))
        self.index.replace.assert_not_called()

    def test_failed_encoding_does_not_replace_existing_index(self):
        self.encoder.encode.side_effect = ServiceError("offline")
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))
        self.index.replace.assert_not_called()

    def test_failed_replacement_propagates(self):
        self.index.replace.side_effect = ServiceError("storage failure")
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))

    def test_document_ids_and_source_paths_are_validated_before_chunking(self):
        for documents in ([self.doc, self.doc], [replace(self.doc, path="/tmp/example")],
                          [replace(self.doc, path="../example")], [None],
                          [replace(self.doc, text="\u200b")]):
            with self.subTest(documents=documents):
                self.loader.load.return_value = documents
                with self.assertRaises(ServiceError):
                    build_index(self.cfg, Path("knowledge"))
        self.chunker.split_all.assert_not_called()
        self.index_components.assert_not_called()

    def test_chunk_matches_exact_original_text_and_metadata(self):
        for chunk in (replace(self.chunks[0], text="wrong"),
                      replace(self.chunks[0], end=9),
                      replace(self.chunks[0], path="another.md"),
                      replace(self.chunks[0], title="wrong title"),
                      replace(self.chunks[0], doc_id="other")):
            self.chunker.split_all.return_value = [chunk]
            with self.subTest(chunk=chunk), self.assertRaises(ServiceError):
                build_index(self.cfg, Path("knowledge"))
        self.index_components.assert_not_called()

    def test_missing_document_text_is_not_silently_ignored(self):
        self.loader.load.return_value = [
            self.doc, Document("extra", "Extra", "extra.md", "missing"),
        ]
        with self.assertRaises(ServiceError):
            build_index(self.cfg, Path("knowledge"))
        self.index_components.assert_not_called()

    def test_oversized_chunk_is_rejected_before_embedding(self):
        with self.assertRaises(ServiceError):
            build_index(replace(self.cfg, max_chars=4, overlap=0), Path("knowledge"))
        self.encoder.encode.assert_not_called()

    def test_malformed_vector_shapes_and_values_are_service_errors(self):
        for vectors in (None, [None, None], ["bad", "bad"], [(True, 0), (1, 1)],
                        [(10 ** 1000,), (1.,)], [(1.,), ("bad",)]):
            self.encoder.encode.return_value = vectors
            with self.subTest(vectors=vectors), self.assertRaises(ServiceError):
                build_index(self.cfg, Path("knowledge"))
        self.index.replace.assert_not_called()
