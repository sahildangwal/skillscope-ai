"""LLM provider abstraction.

The assistant only needs one operation: turn a system prompt and a short
conversation into text. Providers:

* ``OpenAICompatibleProvider``: the OpenAI chat-completions HTTP API, which Groq,
  OpenAI, Ollama and vLLM all serve. Configured by base URL, key and model.
* ``AnthropicProvider``: Claude through the official ``anthropic`` SDK.

``get_provider()`` returns ``None`` in local mode (``SKILLSCOPE_LLM_PROVIDER=none``).
Every failure (no network, rate limit, refusal, bad response) raises
``LLMUnavailable``; callers fall back to template answers instead of failing.
API keys are read server-side only and never logged.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import httpx

from backend.config import get_settings

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"


_INVISIBLE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_GROUP_SPACE = re.compile(r"(?<=\d)[\u202f\u00a0\u2009](?=\d{3}(?!\d))")
MAX_RETRY_WAIT_S = 10.0
MAX_ATTEMPTS = 3


def clean(text: str) -> str:
    """Remove zero-width characters and normalise full-width brackets (【F2】) that some
    models emit; both break citation parsing."""
    text = _INVISIBLE.sub("", text).replace("【", "[").replace("】", "]")
    # "113 118" / "113 118" (narrow or no-break space as a thousands separator) -> "113,118"
    text = _GROUP_SPACE.sub(",", text)
    return text.strip()


class LLMUnavailable(RuntimeError):
    """The LLM could not produce an answer (network, rate limit, refusal, ...)."""


@dataclass(frozen=True)
class LLMResult:
    text: str
    provider: str
    model: str


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, messages: list[dict[str, str]], max_tokens: int = 800) -> LLMResult: ...


class OpenAICompatibleProvider:
    def __init__(self, name: str, base_url: str, api_key: str, model: str, timeout: float = 45.0,
                 transport: httpx.BaseTransport | None = None, reasoning_effort: str | None = None) -> None:
        self.name = name
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport,
                                    headers={"Authorization": f"Bearer {api_key}"})

    def complete(self, system: str, messages: list[dict[str, str]], max_tokens: int = 800) -> LLMResult:
        body = {"model": self.model, "temperature": 0.1, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, *messages]}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        for attempt in range(MAX_ATTEMPTS):
            try:
                r = self._client.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                raise LLMUnavailable(f"{self.name}: network error ({type(exc).__name__})") from None
            if r.status_code != 429 or attempt == MAX_ATTEMPTS - 1:
                break
            # Free tiers limit tokens per minute; wait once if the provider says it is short.
            try:
                wait = float(r.headers.get("retry-after", "inf"))
            except ValueError:
                wait = float("inf")
            if wait > MAX_RETRY_WAIT_S:
                break
            logger.info("%s rate limited; retrying in %.1fs", self.name, wait)
            time.sleep(wait + 0.5)
        if r.status_code == 429:
            raise LLMUnavailable(f"{self.name}: rate limited (retry after {r.headers.get('retry-after', '?')}s)")
        if r.status_code in (401, 403):
            raise LLMUnavailable(f"{self.name}: the API key was rejected (HTTP {r.status_code})")
        if r.status_code >= 400:
            raise LLMUnavailable(f"{self.name}: HTTP {r.status_code}")
        try:
            text = r.json()["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMUnavailable(f"{self.name}: unexpected response format") from None
        if not text.strip():
            raise LLMUnavailable(f"{self.name}: empty answer")
        return LLMResult(clean(text), self.name, self.model)

    def list_models(self) -> list[str]:
        r = self._client.get("/models")
        r.raise_for_status()
        return sorted(m["id"] for m in r.json().get("data", []))


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str | None, effort: str = "low", timeout: float = 45.0) -> None:
        import anthropic

        self._anthropic = anthropic
        self.model = model or ANTHROPIC_DEFAULT_MODEL
        self.effort = effort
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=1)

    def complete(self, system: str, messages: list[dict[str, str]], max_tokens: int = 800) -> LLMResult:
        a = self._anthropic
        try:
            # Server-side refusal fallback: if the model declines, the API re-runs the
            # request on a fallback model inside the same call.
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=max(max_tokens, 2000),  # thinking shares the budget
                system=system,
                messages=messages,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.RateLimitError:
            raise LLMUnavailable("anthropic: rate limited") from None
        except a.AuthenticationError:
            raise LLMUnavailable("anthropic: the API key was rejected") from None
        except a.APIStatusError as exc:
            raise LLMUnavailable(f"anthropic: HTTP {exc.status_code}") from None
        except a.APIConnectionError:
            raise LLMUnavailable("anthropic: network error") from None
        if response.stop_reason == "refusal":
            raise LLMUnavailable("anthropic: the model declined to answer")
        text = clean("".join(b.text for b in response.content if b.type == "text"))
        if not text:
            raise LLMUnavailable("anthropic: empty answer")
        return LLMResult(text, self.name, response.model)


@lru_cache
def get_provider() -> LLMProvider | None:
    s = get_settings()
    if s.llm_provider == "none":
        return None
    if s.llm_provider == "anthropic":
        return AnthropicProvider(s.anthropic_api_key.get_secret_value(), s.llm_model, s.llm_effort,  # type: ignore[union-attr]
                                 s.llm_timeout_s)
    base = s.llm_base_url or (GROQ_BASE_URL if s.llm_provider == "groq" else None)
    return OpenAICompatibleProvider(s.llm_provider, base, s.llm_api_key.get_secret_value(),  # type: ignore[arg-type,union-attr]
                                    s.llm_model, s.llm_timeout_s,  # type: ignore[arg-type]
                                    reasoning_effort=s.llm_reasoning_effort)


def provider_info() -> dict[str, str | None]:
    s = get_settings()
    p = get_provider()
    return {"provider": s.llm_provider, "model": p.model if p else None,
            "mode": "llm" if p else "local (template answers, no LLM)"}
