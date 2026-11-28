"""Direct model-config tests. No server, model launch, or module thread."""
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from pm.utils.operating_system import OperatingSystem
from pm.llm.config import ConnectionConfig, LlmPreset, ModelConfig, load_config, resolve_connection


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("config.example.yaml")

    def test_validation_budget_is_shared_by_presets_and_must_be_positive(self) -> None:
        template = Path("config.example.yaml").read_text(encoding="utf-8")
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

    def test_env_file_supplies_a_missing_credential_without_exporting_it(self) -> None:
        name = "PM_W1_ENV_FILE_SECRET"
        previous = OperatingSystem.environment.pop("PM_ENV_FILE", None)
        try:
            with tempfile.TemporaryDirectory() as directory:
                env_file = Path(directory) / ".env"
                env_file.write_text(f'# local\nexport {name}="file-marker"\n', encoding="utf-8")
                OperatingSystem.environment["PM_ENV_FILE"] = str(env_file)
                config = ConnectionConfig(base_url="http://localhost:8080/v1", model="qwen", api_key_env=name)
                self.assertEqual(config.resolve().api_key.get_secret_value(), "file-marker")
                self.assertNotIn(name, OperatingSystem.environment)
                OperatingSystem.environment[name] = "process-marker"
                self.assertEqual(config.resolve().api_key.get_secret_value(), "process-marker")
        finally:
            OperatingSystem.environment.pop(name, None)
            OperatingSystem.environment.pop("PM_ENV_FILE", None)
            if previous is not None:
                OperatingSystem.environment["PM_ENV_FILE"] = previous

    def test_environment_reference_resolves_once(self) -> None:
        name = "PM_W1_TEST_SECRET"
        previous = OperatingSystem.environment.get(name)
        try:
            OperatingSystem.environment[name] = "first-marker"
            config = ConnectionConfig(base_url="http://localhost:8080/v1", model="qwen", api_key_env=name)
            connection = config.resolve()
            OperatingSystem.environment[name] = "second-marker"
            self.assertEqual(connection.api_key.get_secret_value(), "first-marker")
            self.assertEqual(OperatingSystem.environment[name], "second-marker")
            del OperatingSystem.environment[name]
            with self.assertRaises(ValueError):
                config.resolve()
        finally:
            if previous is None:
                OperatingSystem.environment.pop(name, None)
            else:
                OperatingSystem.environment[name] = previous

    def test_secret_redaction_and_exclusive_credentials(self):
        marker = "credential-marker-not-a-real-key"
        config = ConnectionConfig(base_url="http://localhost/v1", model="qwen", api_key=marker)
        for value in (config, config.resolve()):
            self.assertNotIn(marker, repr(value))
            self.assertNotIn(marker, str(value.model_dump()))
            self.assertNotIn(marker, value.model_dump_json())
        with self.assertRaises(ValidationError) as error:
            ConnectionConfig(base_url="http://localhost/v1", model="qwen", api_key=marker, api_key_env="KEY")
        self.assertNotIn(marker, str(error.exception))

    def test_config_requires_evaluator_and_exactly_one_embedding_service(self):
        values = self.config.model_dump()
        del values["chat"][LlmPreset.UnitTestEvaluator]
        with self.assertRaises(ValidationError):
            ModelConfig.model_validate(values)
        with self.assertRaises(ValidationError):
            ModelConfig.model_validate({**self.config.model_dump(), "embedding_overrides": {}})

    def test_relative_script_and_old_cache_use_config_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            text = Path("config.example.yaml").read_text(encoding="utf-8").replace(
                "embedding:\n", "embedding:\n  cache_dir: .runtime/embeddings\n")
            text = text.replace('startup_script: ""', 'startup_script: "start.ps1"')
            path.write_text(text, encoding="utf-8")
            config = load_config(path)
            self.assertEqual(resolve_connection(config).startup_script, Path(directory) / "start.ps1")
            from pm.llm.cache import cache_root
            self.assertNotIn("cache_dir", config.embedding.model_fields)
            self.assertNotIn("_previous_cache_dir", config.embedding.__private_attributes__)

    def test_cognitive_control_section_stays_a_plain_mapping(self):
        # The runtime must not import workflows, so it keeps the section as it
        # is. ControlConfig validates it during assembly and rejects an
        # unknown key there rather than ignoring it.
        self.assertEqual(self.config.cognitive_control, {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.yaml"
            text = (Path("config.example.yaml").read_text(encoding="utf-8")
                    + "cognitive_control:\n  post_reply_seconds: 900\n")
            path.write_text(text, encoding="utf-8")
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
