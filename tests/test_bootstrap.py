import os
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from rag.bootstrap import create_service, load_settings
from rag.contracts import ServiceError, Settings
from rag.service import RagService


class BootstrapTests(unittest.TestCase):
    def test_defaults_allow_build_before_calibration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_settings(), Settings())

    def test_environment_overrides(self):
        values = dict(MIN_SCORE="0.42", DB_PATH="tmp/index", TOP_K="3",
                      MAX_CHARS="400", CHUNK_OVERLAP="20", TIMEOUT_S="15",
                      CHAT_MODEL="test-chat", EMBED_MODEL="test-embed",
                      OLLAMA_BASE_URL="http://localhost:11434", MAX_QUESTION="100")
        with patch.dict(os.environ, values, clear=True):
            cfg = load_settings()
        self.assertEqual(cfg.min_score, .42)
        self.assertEqual((cfg.top_k, cfg.max_chars, cfg.overlap, cfg.timeout_s, cfg.max_question),
                         (3, 400, 20, 15, 100))
        self.assertEqual((cfg.chat_model, cfg.embed_model, cfg.db_path, cfg.base_url),
                         ("test-chat", "test-embed", "tmp/index", "http://localhost:11434"))

    def test_threshold_boundaries(self):
        for value in ("-1", "0", "1"):
            with patch.dict(os.environ, {"MIN_SCORE": value}, clear=True):
                self.assertEqual(load_settings().min_score, float(value))

    def test_invalid_thresholds(self):
        for value in ("", "abc", "nan", "inf", "-inf", "1.001", "-1.001"):
            with self.subTest(value=value), patch.dict(os.environ, {"MIN_SCORE": value}, clear=True):
                with self.assertRaises(ServiceError):
                    load_settings()

    def test_invalid_other_settings(self):
        for env in ({"TOP_K": "0"}, {"MAX_CHARS": "100", "CHUNK_OVERLAP": "100"},
                    {"TIMEOUT_S": "bad"}, {"OLLAMA_BASE_URL": "file:///tmp/a"},
                    {"EMBED_MODEL": " "}, {"MAX_QUESTION": "-1"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ServiceError):
                    load_settings()

    def test_serving_requires_calibrated_threshold(self):
        with self.assertRaises(ServiceError):
            create_service(Settings())

    def test_wiring_with_all_team_components(self):
        cfg = Settings(min_score=.3)
        specs = {"encoder": "OllamaEncoder", "index": "ChromaIndex",
                 "retrieval": "VectorRetriever", "generation": "OllamaGenerator"}
        modules, constructors = {}, {}
        for name, component in specs.items():
            module = ModuleType(f"rag.{name}")
            constructor = Mock(name=component)
            setattr(module, component, constructor)
            modules[module.__name__] = module
            constructors[name] = constructor
        with patch.dict(sys.modules, modules):
            service = create_service(cfg)
        self.assertIsInstance(service, RagService)
        constructors["encoder"].assert_called_once_with(cfg)
        constructors["index"].assert_called_once_with(cfg)
        constructors["retrieval"].assert_called_once_with(
            cfg, constructors["encoder"].return_value, constructors["index"].return_value)
        constructors["generation"].assert_called_once_with(cfg)
        self.assertIs(service.retriever, constructors["retrieval"].return_value)
        self.assertIs(service.generator, constructors["generation"].return_value)

    def test_missing_component_is_a_service_error(self):
        with patch.dict(sys.modules, {"rag.generation": None}):
            with self.assertRaises(ServiceError):
                create_service(Settings(min_score=.3))

    def test_invalid_ports_credentials_and_query_strings(self):
        for url in ("http://localhost:99999", "http://localhost:wrong",
                    "http://user:pass@localhost", "http://@localhost",
                    "http://localhost/?key=secret", "http://local host"):
            with self.subTest(url=url), patch.dict(os.environ, {"OLLAMA_BASE_URL": url}, clear=True):
                with self.assertRaises(ServiceError):
                    load_settings()
