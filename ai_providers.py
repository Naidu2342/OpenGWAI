"""Multi-provider Bring-Your-Own-Key (BYOK) LLM client for OpenGWAI.

Supports OpenAI, Google Gemini, Hugging Face, Anthropic (Claude), Groq,
OpenRouter, DeepSeek, and any custom OpenAI-compatible endpoint.

API keys are passed directly per call and are never logged or persisted.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


REQUEST_TIMEOUT_SECONDS = 90
CUSTOM_MODEL_OPTION = "Custom model..."

PROVIDERS: dict[str, dict[str, Any]] = {
    "OpenAI": {
        "api_type": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
        "requires_api_key": True,
        "key_placeholder": "sk-...",
        "key_url": "https://platform.openai.com/api-keys",
        "help": "Use any OpenAI chat model with your OpenAI API key.",
    },
    "Google Gemini": {
        "api_type": "gemini",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/interactions",
        "models": ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
        "requires_api_key": True,
        "key_placeholder": "AIza...",
        "key_url": "https://aistudio.google.com/apikey",
        "help": "Uses Google Gemini Interactions REST API.",
    },
    "Hugging Face": {
        "api_type": "huggingface",
        "models": [
            "Qwen/Qwen2.5-72B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            "mistralai/Mistral-Small-24B-Instruct-2501",
        ],
        "requires_api_key": True,
        "key_placeholder": "hf_...",
        "key_url": "https://huggingface.co/settings/tokens",
        "help": "Requires a Hugging Face access token with Read / Inference permissions.",
    },
    "Anthropic (Claude)": {
        "api_type": "anthropic",
        "endpoint": "https://api.anthropic.com/v1/messages",
        "models": ["claude-sonnet-4-20250514", "claude-3-5-haiku-latest"],
        "requires_api_key": True,
        "key_placeholder": "sk-ant-...",
        "key_url": "https://console.anthropic.com/settings/keys",
        "help": "Uses Anthropic Messages REST API.",
    },
    "Groq": {
        "api_type": "openai_compat",
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "requires_api_key": True,
        "key_placeholder": "gsk_...",
        "key_url": "https://console.groq.com/keys",
        "help": "Fast inference via Groq's OpenAI-compatible API.",
    },
    "OpenRouter": {
        "api_type": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "openai/gpt-4o-mini",
            "google/gemini-2.5-flash",
            "anthropic/claude-sonnet-4",
        ],
        "requires_api_key": True,
        "key_placeholder": "sk-or-...",
        "key_url": "https://openrouter.ai/keys",
        "help": "Access 100+ models from multiple providers using one key.",
    },
    "DeepSeek": {
        "api_type": "openai_compat",
        "base_url": "https://api.deepseek.com",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "requires_api_key": True,
        "key_placeholder": "sk-...",
        "key_url": "https://platform.deepseek.com/api_keys",
        "help": "Uses DeepSeek's OpenAI-compatible chat completions API.",
    },
    "Custom (OpenAI-Compatible)": {
        "api_type": "openai_compat",
        "base_url": "",
        "models": [],
        "requires_api_key": False,
        "key_placeholder": "Optional for local servers (e.g., Ollama)",
        "key_url": "",
        "help": (
            "Connect any OpenAI-compatible provider (Ollama, LM Studio, Together AI, "
            "Mistral, Fireworks, xAI, vLLM, etc.)."
        ),
    },
}


class AIProviderError(Exception):
    """Normalized error raised by BYOK AI providers."""

    def __init__(self, message: str, kind: str = "api") -> None:
        super().__init__(message)
        self.message = message
        self.kind = kind


def _sanitize(text: str, api_key: str) -> str:
    """Redact API key if an upstream error message accidentally echoes it."""
    if api_key and api_key in text:
        return text.replace(api_key, "***")
    return text


def _extract_error_message(raw_body: str, api_key: str) -> str:
    """Best-effort extraction of human-readable error text from JSON responses."""
    raw_body = (raw_body or "").strip()
    if not raw_body:
        return "No additional details returned by provider."

    try:
        data = json.loads(raw_body)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("detail") or err.get("type")
                if msg:
                    return _sanitize(str(msg), api_key)
            elif isinstance(err, str) and err:
                return _sanitize(err, api_key)

            for key in ("message", "detail"):
                if data.get(key):
                    return _sanitize(str(data[key]), api_key)
    except (ValueError, TypeError):
        pass

    snippet = raw_body[:300] + ("..." if len(raw_body) > 300 else "")
    return _sanitize(snippet, api_key)


def _classify_http_error(provider: str, status_code: int, raw_body: str, api_key: str) -> AIProviderError:
    detail = _extract_error_message(raw_body, api_key)

    if status_code in (401, 403):
        return AIProviderError(
            f"Authentication failed for {provider} (HTTP {status_code}): {detail}",
            kind="auth",
        )
    if status_code == 429:
        return AIProviderError(
            f"Rate limit or quota exceeded for {provider} (HTTP 429): {detail}",
            kind="rate_limit",
        )
    if status_code == 503:
        return AIProviderError(
            f"{provider} service or model is temporarily unavailable/loading (HTTP 503): {detail}",
            kind="loading",
        )
    if status_code == 404:
        return AIProviderError(
            f"Model or endpoint not found on {provider} (HTTP 404): {detail}",
            kind="config",
        )
    return AIProviderError(
        f"{provider} API error (HTTP {status_code}): {detail}",
        kind="api",
    )


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    provider: str,
    api_key: str,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "User-Agent": "OpenGWAI/1.0",
        **headers,
    }
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise _classify_http_error(provider, exc.code, err_body, api_key) from exc
    except urllib.error.URLError as exc:
        reason = _sanitize(str(exc.reason), api_key)
        raise AIProviderError(
            f"Could not connect to {provider}: {reason}",
            kind="network",
        ) from exc
    except TimeoutError as exc:
        raise AIProviderError(
            f"Request to {provider} timed out after {REQUEST_TIMEOUT_SECONDS}s.",
            kind="network",
        ) from exc

    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise AIProviderError(
            f"{provider} returned a non-JSON response.",
            kind="api",
        ) from exc

    if not isinstance(parsed, dict):
        raise AIProviderError(
            f"{provider} returned an unexpected response structure.",
            kind="api",
        )
    return parsed


def _normalize_chat_completions_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise AIProviderError(
            "Please enter a Base URL for your custom OpenAI-compatible provider.",
            kind="config",
        )
    if not (url.startswith("http://") or url.startswith("https://")):
        raise AIProviderError(
            "Base URL must start with http:// or https://.",
            kind="config",
        )
    if url.endswith("/chat/completions"):
        return url
    return f"{url}/chat/completions"


def _supports_temperature(model: str) -> bool:
    model_lower = model.lower()
    if model_lower.startswith(("o1", "o3", "o4")):
        return False
    if "reasoner" in model_lower:
        return False
    return True


def _call_openai_compat(
    provider: str,
    model: str,
    prompt: str,
    api_key: str,
    base_url: str,
    max_tokens: int,
) -> str:
    url = _normalize_chat_completions_url(base_url)

    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if provider == "OpenRouter":
        headers["X-Title"] = "OpenGWAI"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if _supports_temperature(model):
        payload["temperature"] = 0.5
        payload["max_tokens"] = max_tokens

    data = _post_json(url, payload, headers, provider, api_key)

    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise AIProviderError(f"{provider} returned no completion choices.", kind="api")

    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        text = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        ).strip()
    else:
        text = str(content or "").strip()

    if not text:
        raise AIProviderError(f"{provider} returned an empty response.", kind="api")
    return text


def _call_gemini(
    provider: str,
    model: str,
    prompt: str,
    api_key: str,
    endpoint: str,
) -> str:
    headers = {
        "x-goog-api-key": api_key,
        "Api-Revision": "2026-05-20",
    }
    payload = {
        "model": model,
        "input": prompt,
    }
    data = _post_json(endpoint, payload, headers, provider, api_key)

    texts: list[str] = []
    # Current Interactions API response schema: steps -> model_output -> content
    for step in data.get("steps") or []:
        if isinstance(step, dict) and step.get("type") == "model_output":
            for item in step.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
                    texts.append(str(item["text"]))

    if not texts:
        # Fallback for older Interactions API response schema: outputs
        for out in data.get("outputs") or []:
            if isinstance(out, dict) and out.get("type") == "text" and out.get("text"):
                texts.append(str(out["text"]))

    result = "\n".join(texts).strip()
    if not result:
        raise AIProviderError("Google Gemini returned an empty response.", kind="api")
    return result


def _call_anthropic(
    provider: str,
    model: str,
    prompt: str,
    api_key: str,
    endpoint: str,
    max_tokens: int,
) -> str:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    data = _post_json(endpoint, payload, headers, provider, api_key)

    texts = [
        str(block["text"])
        for block in (data.get("content") or [])
        if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
    ]
    result = "\n".join(texts).strip()
    if not result:
        raise AIProviderError("Anthropic returned an empty response.", kind="api")
    return result


def _call_huggingface(
    provider: str,
    model: str,
    prompt: str,
    api_key: str,
    max_tokens: int,
) -> str:
    try:
        from huggingface_hub import InferenceClient
    except ImportError as exc:
        raise AIProviderError(
            "The 'huggingface_hub' package is not installed. Run: pip install huggingface_hub",
            kind="config",
        ) from exc

    try:
        client = InferenceClient(model=model, token=api_key)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.5,
        )
        content = response.choices[0].message.content
    except Exception as exc:
        msg = _sanitize(str(exc), api_key)
        lower = msg.lower()
        if "429" in lower or "rate" in lower or "too many" in lower:
            raise AIProviderError(
                f"Hugging Face rate limit hit: {msg}",
                kind="rate_limit",
            ) from exc
        if "401" in lower or "403" in lower or "unauthorized" in lower:
            raise AIProviderError(
                f"Invalid or unauthorized Hugging Face token: {msg}",
                kind="auth",
            ) from exc
        if "503" in lower or "loading" in lower:
            raise AIProviderError(
                f"Hugging Face model is loading: {msg}",
                kind="loading",
            ) from exc
        if "404" in lower or "not found" in lower:
            raise AIProviderError(
                f"Hugging Face model not found: {msg}",
                kind="config",
            ) from exc
        raise AIProviderError(f"Hugging Face API error: {msg}", kind="api") from exc

    result = str(content or "").strip()
    if not result:
        raise AIProviderError("Hugging Face returned an empty response.", kind="api")
    return result


def generate_with_provider(
    provider: str,
    model: str,
    prompt: str,
    api_key: str = "",
    base_url: str = "",
    max_tokens: int = 4096,
) -> str:
    """Generate a text completion using the user's chosen provider and API key."""
    if provider not in PROVIDERS:
        raise AIProviderError(f"Unsupported AI provider: {provider}", kind="config")

    cfg = PROVIDERS[provider]
    clean_model = (model or "").strip()
    clean_key = (api_key or "").strip()
    clean_base_url = (base_url or cfg.get("base_url", "")).strip()

    if not clean_model:
        raise AIProviderError(f"Please specify a model name for {provider}.", kind="config")

    if cfg.get("requires_api_key", True) and not clean_key:
        raise AIProviderError(
            f"Please enter your {provider} API key in the sidebar.",
            kind="config",
        )

    api_type = cfg["api_type"]
    if api_type == "openai_compat":
        return _call_openai_compat(
            provider=provider,
            model=clean_model,
            prompt=prompt,
            api_key=clean_key,
            base_url=clean_base_url,
            max_tokens=max_tokens,
        )
    if api_type == "gemini":
        return _call_gemini(
            provider=provider,
            model=clean_model,
            prompt=prompt,
            api_key=clean_key,
            endpoint=cfg["endpoint"],
        )
    if api_type == "anthropic":
        return _call_anthropic(
            provider=provider,
            model=clean_model,
            prompt=prompt,
            api_key=clean_key,
            endpoint=cfg["endpoint"],
            max_tokens=max_tokens,
        )
    if api_type == "huggingface":
        return _call_huggingface(
            provider=provider,
            model=clean_model,
            prompt=prompt,
            api_key=clean_key,
            max_tokens=max_tokens,
        )

    raise AIProviderError(f"Unsupported provider API type: {api_type}", kind="config")
