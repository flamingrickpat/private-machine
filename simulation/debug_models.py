"""Choose the four-slot local Qwen connection for operator-run debugging sessions."""

from pathlib import Path

from pm.llm.config import ConnectionConfig, LlmPreset, ModelConfig, load_config


def debug_model_config(path: Path, *, local_qwen: bool) -> ModelConfig:
    config = load_config(path)
    if local_qwen:
        endpoint = "http://127.0.0.1:8080/v1"
        configured = config.chat[LlmPreset.Default]
        if configured.base_url == endpoint:
            local = configured
        else:
            local = ConnectionConfig(base_url=endpoint, model="qwen", max_concurrent_requests=4,
                                     override_context=98000, io=config.inference_io)
        config.chat = dict.fromkeys(config.chat, local)
        config.compiler_endpoints = dict.fromkeys(config.compiler_endpoints, local)
    return config
