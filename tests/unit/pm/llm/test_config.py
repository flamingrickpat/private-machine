"""Direct model-config tests. No server, model launch, or module thread."""
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from pm.llm.config import ConnectionConfig, LlmPreset, ModelConfig, load_config, resolve_connection


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("config.yaml.example")

    def test_validation_budget_is_shared_by_presets_and_must_be_positive(self) -> None:
        template = Path("config.yaml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.yaml"
            for value in ("1", "3", "0", "true"):
                path.write_text(template.replace("validation_attempts: 10", f"validation_attempts: {value}"), encoding="utf-8")
                if value in {"0", "true"}:
                    with self.assertRaises(ValidationError):
                        load_config(path)
                    continue
                config = load_config(path)
                for preset in LlmPreset:
                    self.assertEqual(resolve_connection(config, preset=preset).io.validation_attempts, int(value))

    def test_default_and_named_startup_forms(self):
        default = resolve_connection(self.config)
        self.assertEqual(default, resolve_connection(self.config, preset="Default"))
        self.assertEqual(default.model, "qwen")
        self.assertEqual(default.base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(default, resolve_connection(self.config, preset=LlmPreset.UnitTestEvaluator))

    def test_explicit_form_needs_no_config(self):
        connection = resolve_connection(base_url="http://localhost:8081/v1/", model="other", api_key="marker-secret")
        self.assertEqual(connection.base_url, "http://localhost:8081/v1")
        self.assertEqual(connection.api_key.get_secret_value(), "marker-secret")

    def test_unknown_mixed_and_partial_forms_fail(self):
        with self.assertRaises(ValueError):
            resolve_connection(self.config, preset="Missing")
        with self.assertRaises(ValueError):
            resolve_connection(self.config, preset="Default", base_url="http://localhost:8080")
        with self.assertRaises(ValueError):
            resolve_connection(base_url="http://localhost:8080", model="qwen")
        with self.assertRaises(ValueError):
            resolve_connection()

    def test_retired_environment_credential_reports_the_yaml_migration(self) -> None:
        config = ConnectionConfig(base_url="http://localhost/v1", model="qwen", api_key_env="OLD_TOKEN")
        with self.assertRaisesRegex(ValueError, "Move OLD_TOKEN into api_key"):
            config.resolve()

    def test_secret_redaction_survives_resolution(self) -> None:
        marker = "credential-marker-not-a-real-key"
        config = ConnectionConfig(base_url="http://localhost/v1", model="qwen", api_key=marker)
        self.assertEqual(config.resolve().api_key.get_secret_value(), marker)
        for value in (config, config.resolve()):
            self.assertNotIn(marker, repr(value))
            self.assertNotIn(marker, str(value.model_dump()))
            self.assertNotIn(marker, value.model_dump_json())

    def test_legacy_and_literal_credentials_cannot_be_used_together(self) -> None:
        marker = "credential-marker-not-a-real-key"
        config = ConnectionConfig(base_url="http://localhost/v1", model="qwen", api_key=marker, api_key_env="KEY")
        with self.assertRaisesRegex(ValueError, "Move KEY into api_key") as error:
            config.resolve()
        self.assertNotIn(marker, str(error.exception))

    def test_config_requires_evaluator_and_exactly_one_embedding_service(self):
        values = self.config.model_dump()
        del values["chat"][LlmPreset.UnitTestEvaluator]
        with self.assertRaises(ValidationError):
            ModelConfig.model_validate(values)
        with self.assertRaises(ValidationError):
            ModelConfig.model_validate({**self.config.model_dump(), "embedding_overrides": {}})

    def test_relative_script_resolves_and_old_embedding_cache_is_discarded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            text = Path("config.yaml.example").read_text(encoding="utf-8").replace(
                "embedding:\n", "embedding:\n  cache_dir: .runtime/embeddings\n")
            text = text.replace("startup_script: null", 'startup_script: "start.ps1"', 1)
            path.write_text(text, encoding="utf-8")
            config = load_config(path)
            self.assertEqual(resolve_connection(config).startup_script, Path(directory) / "start.ps1")
            self.assertNotIn("cache_dir", config.embedding.model_dump())
            self.assertNotIn("legacy_cache_dir", config.embedding.model_dump())

    def test_cognitive_control_section_stays_a_plain_mapping(self) -> None:
        # Workflow assembly validates the keys. The runtime preserves the supplied mapping.
        self.assertEqual(self.config.cognitive_control["post_reply_seconds"], 600)
        without_limits = self.config.model_dump(exclude={"cognitive_control"})
        self.assertEqual(ModelConfig.model_validate(without_limits).cognitive_control, {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            example = Path("config.yaml.example").read_text(encoding="utf-8")
            before, _ = example.split("\ncognitive_control:\n", 1)
            path.write_text(before + "\ncognitive_control:\n  post_reply_seconds: 900\n", encoding="utf-8")
            self.assertEqual(load_config(path).cognitive_control, {"post_reply_seconds": 900})

    def test_credentials_in_urls_are_rejected_without_echo(self):
        with self.assertRaises(ValidationError) as error:
            ConnectionConfig(base_url="http://user:private-marker@localhost/v1", model="qwen")
        self.assertNotIn("private-marker", str(error.exception))

    def test_invalid_yaml_never_echoes_a_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            path.write_text('api_key: "private-marker\n', encoding="utf-8")
            with self.assertRaises(ValueError) as error:
                load_config(path)
            self.assertNotIn("private-marker", str(error.exception))


if __name__ == "__main__":
    unittest.main()
