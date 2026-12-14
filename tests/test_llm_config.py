from __future__ import annotations

import pytest

from llm_config import (
    LOCAL_PLACEHOLDER_KEY,
    build_llm_subprocess_env,
    default_api_key_env,
    resolve_llm_config,
)


def test_default_provider_env_mapping():
    assert default_api_key_env("openai/gpt-5.5") == "OPENAI_API_KEY"
    assert default_api_key_env("cerebras/gpt-oss-120b") == "CEREBRAS_API_KEY"
    assert default_api_key_env("anthropic/claude-sonnet-4-5") == "ANTHROPIC_API_KEY"
    assert default_api_key_env("gemini/gemini-2.5-pro") == "GEMINI_API_KEY"
    assert default_api_key_env("openrouter/openai/gpt-5.5") == "OPENROUTER_API_KEY"


def test_cloud_provider_uses_provider_key_or_unified_salt_api_key():
    cfg = resolve_llm_config("openai/gpt-5.5", api_base="", environ={"OPENAI_API_KEY": "sk-test"})
    assert cfg.api_base == ""
    assert cfg.api_key == "sk-test"
    assert cfg.key_source == "OPENAI_API_KEY"
    assert cfg.target_env_var == "OPENAI_API_KEY"

    env = build_llm_subprocess_env(
        {"OPENAI_API_BASE": "http://stale:9000/v1"},
        api_base=cfg.api_base,
        api_key=cfg.api_key,
        target_env_var=cfg.target_env_var,
    )
    assert "OPENAI_API_BASE" not in env
    assert "OPENAI_BASE_URL" not in env
    assert env["OPENAI_API_KEY"] == "sk-test"

    # Unified SALT_API_KEY fallback routes into the provider's expected env var.
    cfg_cerebras = resolve_llm_config("cerebras/gpt-oss-120b", api_base="", environ={"SALT_API_KEY": "csk-unified"})
    assert cfg_cerebras.api_key == "csk-unified"
    assert cfg_cerebras.key_source == "SALT_API_KEY"
    assert cfg_cerebras.target_env_var == "CEREBRAS_API_KEY"
    env_c = build_llm_subprocess_env({}, api_base=cfg_cerebras.api_base, api_key=cfg_cerebras.api_key, target_env_var=cfg_cerebras.target_env_var)
    assert env_c["CEREBRAS_API_KEY"] == "csk-unified"


def test_custom_api_key_env_override_for_any_provider():
    cfg = resolve_llm_config(
        "anthropic/claude-sonnet-4-5",
        api_base="",
        api_key_env="MY_CLAUDE_KEY",
        environ={"MY_CLAUDE_KEY": "sk-ant-custom"},
    )
    assert cfg.api_key == "sk-ant-custom"
    assert cfg.key_source == "MY_CLAUDE_KEY"
    assert cfg.target_env_var == "ANTHROPIC_API_KEY"

    with pytest.raises(RuntimeError, match="MY_CLAUDE_KEY"):
        resolve_llm_config("anthropic/claude-sonnet-4-5", api_base="", api_key_env="MY_CLAUDE_KEY", environ={})


def test_local_gpu_server_works_without_key_and_supports_optional_auth():
    cfg = resolve_llm_config(
        "openai/google/gemma-4-E4B-it",
        api_base="http://127.0.0.1:9000/v1",
        environ={},
    )
    assert cfg.api_base == "http://127.0.0.1:9000/v1"
    assert cfg.api_key == LOCAL_PLACEHOLDER_KEY
    assert cfg.target_env_var == "OPENAI_API_KEY"

    env = build_llm_subprocess_env({}, api_base=cfg.api_base, api_key=cfg.api_key, target_env_var=cfg.target_env_var)
    assert env["OPENAI_API_BASE"] == "http://127.0.0.1:9000/v1"
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9000/v1"
    assert env["OPENAI_API_KEY"] == LOCAL_PLACEHOLDER_KEY

    cfg_auth = resolve_llm_config(
        "openai/google/gemma-4-E4B-it",
        api_base="http://127.0.0.1:9000/v1",
        api_key_env="VLLM_TOKEN",
        environ={"VLLM_TOKEN": "secret-token"},
    )
    assert cfg_auth.api_key == "secret-token"
    assert cfg_auth.key_source == "VLLM_TOKEN"


def test_missing_cloud_key_errors_only_when_required():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        resolve_llm_config("openai/gpt-5.5", api_base="", require_api_key=True, environ={})

    cfg = resolve_llm_config("openai/gpt-5.5", api_base="", require_api_key=False, environ={})
    assert cfg.api_key == ""
