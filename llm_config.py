"""Unified LLM endpoint and API-key resolution for SALT.

Supports three common setups with one consistent CLI / environment interface:
  1. Cloud providers (OpenAI, Cerebras, Anthropic, Gemini, OpenRouter, etc.):
     reads provider-specific env vars (OPENAI_API_KEY, CEREBRAS_API_KEY, ...)
     or the unified fallback SALT_API_KEY.
  2. Local GPU servers (vLLM, SGLang, Ollama, LM Studio):
     set --api-base http://HOST:PORT/v1 (or SALT_API_BASE). No API key is
     required unless the server enforces auth (use --api-key-env VAR).
  3. Custom providers or custom key variable names:
     pass --api-key-env MY_KEY_VAR (and optionally --api-base URL).

If a `.env` file exists in the repository root or current directory, it is
loaded automatically without overriding already-exported shell variables.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "groq": "GROQ_API_KEY",
    "together": "TOGETHER_API_KEY",
    "together_ai": "TOGETHER_API_KEY",
    "fireworks_ai": "FIREWORKS_API_KEY",
    "xai": "XAI_API_KEY",
}

LOCAL_PLACEHOLDER_KEY = "not-needed"


@dataclass(frozen=True)
class ResolvedLLMConfig:
    model: str
    api_base: str
    api_key: str
    key_source: str | None
    target_env_var: str


def load_dotenv_if_present(root: Path | None = None) -> None:
    """Load `.env` without overriding existing shell environment variables."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    candidates = [Path.cwd() / ".env"]
    if root is not None:
        candidates.append(root / ".env")
    candidates.append(Path(__file__).resolve().parent / ".env")
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        load_dotenv(resolved, override=False)


def model_provider(model: str) -> str:
    """Extract LiteLLM provider prefix (e.g. 'openai/gpt-5.5' -> 'openai')."""
    if "/" in model:
        return model.split("/", 1)[0].strip().lower()
    lower = model.strip().lower()
    if lower.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    if lower.startswith("claude-"):
        return "anthropic"
    if lower.startswith("gemini-"):
        return "gemini"
    return "openai"


def default_api_key_env(model: str) -> str:
    """Return the standard environment variable name expected by LiteLLM/Aider."""
    provider = model_provider(model)
    return PROVIDER_API_KEY_ENV.get(provider, "OPENAI_API_KEY")


def resolve_llm_config(
    model: str,
    *,
    api_base: str | None = None,
    api_key_env: str | None = None,
    require_api_key: bool = True,
    environ: Mapping[str, str] | None = None,
) -> ResolvedLLMConfig:
    """Resolve endpoint URL, API key value, and target provider env var."""
    if environ is None:
        load_dotenv_if_present()
        env = os.environ
    else:
        env = environ

    resolved_base = (api_base if api_base is not None else env.get("SALT_API_BASE", "")).strip()
    is_custom_endpoint = bool(resolved_base)
    target_env_var = "OPENAI_API_KEY" if is_custom_endpoint else default_api_key_env(model)

    if api_key_env:
        key_val = env.get(api_key_env, "").strip()
        if not key_val:
            if require_api_key:
                raise RuntimeError(
                    f"Environment variable '{api_key_env}' is not set. "
                    f"Export it in your shell (export {api_key_env}=...) or add it to .env."
                )
            return ResolvedLLMConfig(model, resolved_base, "", None, target_env_var)
        return ResolvedLLMConfig(model, resolved_base, key_val, api_key_env, target_env_var)

    if is_custom_endpoint:
        for var in ("SALT_API_KEY", "OPENAI_API_KEY"):
            key_val = env.get(var, "").strip()
            if key_val:
                return ResolvedLLMConfig(model, resolved_base, key_val, var, target_env_var)
        return ResolvedLLMConfig(model, resolved_base, LOCAL_PLACEHOLDER_KEY, None, target_env_var)

    # Cloud provider (no custom --api-base): check provider env var first, then SALT_API_KEY.
    candidates = [target_env_var]
    if "SALT_API_KEY" not in candidates:
        candidates.append("SALT_API_KEY")
    for var in candidates:
        key_val = env.get(var, "").strip()
        if key_val:
            return ResolvedLLMConfig(model, "", key_val, var, target_env_var)

    if require_api_key:
        raise RuntimeError(
            f"No API key found for model '{model}'. "
            f"Set {target_env_var} (or SALT_API_KEY) in your shell / .env, "
            f"pass --api-key-env <VAR> for a custom variable, "
            f"or pass --api-base http://HOST:PORT/v1 for a local GPU server."
        )
    return ResolvedLLMConfig(model, "", "", None, target_env_var)


def build_llm_subprocess_env(
    base_env: Mapping[str, str],
    *,
    api_base: str,
    api_key: str,
    target_env_var: str = "OPENAI_API_KEY",
) -> dict[str, str]:
    """Build subprocess env for Aider/LiteLLM without leaking stray endpoint overrides."""
    env = dict(base_env)
    if api_base:
        env["OPENAI_API_BASE"] = api_base
        env["OPENAI_BASE_URL"] = api_base
    else:
        env.pop("OPENAI_API_BASE", None)
        env.pop("OPENAI_BASE_URL", None)
    if api_key:
        env[target_env_var] = api_key
    return env
