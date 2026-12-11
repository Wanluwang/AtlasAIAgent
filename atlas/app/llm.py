
import logging
from dataclasses import dataclass
from typing import Literal
import re
import httpx

from atlas.app.config import settings
import asyncio
import json
import random
from typing import Any

from anthropic import (
    AsyncAnthropic,
    APIConnectionError as AnthropicConnectionError,
    APITimeoutError as AnthropicTimeoutError,
    RateLimitError as AnthropicRateLimitError,
    APIStatusError as AnthropicAPIStatusError,
)

from openai import (
    AsyncOpenAI,
    APIConnectionError as OpenAIConnectionError,
    APITimeoutError as OpenAITimeoutError,
    RateLimitError as OpenAIRateLimitError,
    APIStatusError as OpenAIAPIStatusError,
)

logger = logging.getLogger(__name__)

ProviderName = Literal[
    "anthropic",
    "cerebras",
    "gemini",
    "groq",
    "ollama",
    "demo",
]


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the selected LLM provider."""

    provider: ProviderName
    model: str
    demo: bool = False


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM provider configuration is invalid."""


_selected_config: ModelConfig | None = None


def _get_api_key(provider_name: str) -> str:
    """Return a provider API key without exposing it in logs."""

    key_setting = getattr(
        settings,
        f"{provider_name}_api_key",
        None,
    )

    if key_setting is None:
        return ""

    return key_setting.get_secret_value().strip()


def _get_model_name(provider_name: str) -> str:
    """Return the configured model name."""

    return getattr(settings, f"{provider_name}_model")


def _is_provider_configured(provider_name: str) -> bool:
    """Check whether a provider has sufficient configuration."""

    if provider_name == "ollama":
        return True

    return bool(_get_api_key(provider_name))


def _check_ollama() -> bool:
    """Check whether the Ollama server is reachable."""

    url = settings.ollama_base_url.rstrip("/") + "/api/tags"

    try:
        with httpx.Client(
            timeout=settings.provider_detection_timeout
        ) as client:
            response = client.get(url)
            response.raise_for_status()
            return True

    except (httpx.HTTPError, OSError):
        logger.debug("Ollama is unavailable.")
        return False


def _detect_provider_uncached() -> ModelConfig:
    """Detect the first available provider in configured order."""
    
    # Force global demo mode when ATLAS_DEMO=1.
    if settings.demo:
        logger.info("Global demo mode enabled. Skipping live provider detection.")
        return ModelConfig(
            provider="demo",
            model="demo",
            demo=True,
        )

    if settings.llm_provider != "auto":
        selected = settings.llm_provider

        if selected == "ollama":
            if not _check_ollama():
                raise LLMConfigurationError(
                    "Ollama was explicitly selected but is unavailable."
                )

        elif not _get_api_key(selected):
            raise LLMConfigurationError(
                f"Provider '{selected}' was selected, "
                "but its API key is missing."
            )

        return ModelConfig(
            provider=selected,
            model=_get_model_name(selected),
        )

    providers = [
        item.strip().lower()
        for item in settings.provider_order.split(",")
        if item.strip()
    ]

    for name in providers:
        if name == "ollama":
            if _check_ollama():
                logger.info("Selected LLM provider: ollama")
                return ModelConfig(
                    provider="ollama",
                    model=_get_model_name("ollama"),
                )

        elif _is_provider_configured(name):
            logger.info("Selected LLM provider: %s", name)
            return ModelConfig(
                provider=name,
                model=_get_model_name(name),
            )

    logger.warning(
        "No live LLM provider configured. Using demo mode."
    )

    return ModelConfig(
        provider="demo",
        model="demo",
        demo=True,
    )


def initialize_llm() -> ModelConfig:
    """
    Initialize and cache the provider selection.

    Call this during application startup, before accepting tasks.
    """

    global _selected_config

    if _selected_config is None:
        _selected_config = _detect_provider_uncached()

    return _selected_config


def detect_provider() -> ModelConfig:
    """Return the cached provider configuration."""

    return initialize_llm()


def provider() -> str:
    """Return the selected provider name."""

    return detect_provider().provider


def is_demo() -> bool:
    """Return whether the application is using demo mode."""

    return detect_provider().demo


def model_name() -> str:
    """Return the selected model name."""

    return detect_provider().model


def reset_provider_cache() -> None:
    """Reset provider selection. Intended for tests."""

    global _selected_config
    _selected_config = None
    

class LLMError(RuntimeError):
    """Raised when an LLM request fails."""


class LLMAuthenticationError(LLMError):
    """Raised when provider authentication fails."""


def _get_client(provider_name: str):
    """Create an asynchronous client for the selected provider."""

    api_key = _get_api_key(provider_name)

    if provider_name == "anthropic":
        return AsyncAnthropic(
            api_key=api_key,
            timeout=settings.llm_timeout,
            max_retries=0,
        )

    base_urls = {
        "cerebras": settings.cerebras_base_url,
        "gemini": settings.gemini_base_url,
        "groq": settings.groq_base_url,
    }

    if provider_name in base_urls:
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_urls[provider_name],
            timeout=settings.llm_timeout,
            max_retries=0,
        )

    raise LLMConfigurationError(
        f"Unsupported cloud provider: {provider_name}"
    )

def _is_retryable_error(exc: Exception) -> bool:
    # Anthropic / OpenAI SDK errors
    if isinstance(
        exc,
        (
            AnthropicRateLimitError,
            AnthropicConnectionError,
            AnthropicTimeoutError,
            OpenAIRateLimitError,
            OpenAIConnectionError,
            OpenAITimeoutError,
        ),
    ):
        return True

    if isinstance(
        exc,
        (AnthropicAPIStatusError, OpenAIAPIStatusError),
    ):
        return exc.status_code == 429 or exc.status_code >= 500

    # Ollama / HTTPX errors
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.NetworkError,
        ),
    ):
        return True

    if isinstance(exc, httpx.HTTPStatusError):
        return (
            exc.response.status_code == 429
            or exc.response.status_code >= 500
        )

    if isinstance(exc, asyncio.TimeoutError):
        return True

    return False

def _is_auth_error(exc: Exception) -> bool:
    """Identify authentication and permission errors."""

    if isinstance(
        exc,
        (
            AnthropicAPIStatusError,
            OpenAIAPIStatusError,
        ),
    ):
        return exc.status_code in (401, 403)
    
    # Ollama / HTTPX authentication errors
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (401, 403)

    return False


async def _call_anthropic(
    client: AsyncAnthropic,
    config: ModelConfig,
    prompt: str,
    system: str | None,
    temperature: float,
    max_tokens: int,
) -> str:

    response = await client.messages.create(
        model=config.model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system or "",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return "".join(
        block.text
        for block in response.content
        if getattr(block, "type", None) == "text"
    )


async def _call_openai_compatible(
    client: AsyncOpenAI,
    config: ModelConfig,
    prompt: str,
    system: str | None,
    temperature: float,
    max_tokens: int,
) -> str:

    messages = []

    if system:
        messages.append({
            "role": "system",
            "content": system,
        })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    response = await client.chat.completions.create(
        model=config.model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    content = response.choices[0].message.content

    if not isinstance(content, str):
        raise LLMError(
            "Provider returned an empty or unsupported response."
        )

    return content


async def _complete_once(
    config: ModelConfig,
    prompt: str,
    system: str | None,
    temperature: float,
    max_tokens: int,
) -> str:

    if config.provider == "anthropic":
        async with _get_client("anthropic") as client:
            return await _call_anthropic(
                client,
                config,
                prompt,
                system,
                temperature,
                max_tokens,
            )

    if config.provider in ("cerebras", "gemini", "groq"):
        async with _get_client(config.provider) as client:
            return await _call_openai_compatible(
                client,
                config,
                prompt,
                system,
                temperature,
                max_tokens,
            )
            
    if config.provider == "ollama":
        return await _call_ollama(
            config,
            prompt,
            system,
            temperature,
            max_tokens,
        )

    raise LLMConfigurationError(
        f"Provider '{config.provider}' does not support this operation."
    )


async def complete(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> str:
    """
    Generate a text response using the initialized LLM provider.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2.")

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")

    config = initialize_llm()

    if config.demo:
        raise LLMConfigurationError(
            "Demo mode does not support live model inference yet."
        )

    last_error = None

    for attempt in range(settings.llm_max_retries + 1):
        try:
            response = await asyncio.wait_for(
                _complete_once(
                    config,
                    prompt,
                    system,
                    temperature,
                    max_tokens,
                ),
                timeout=settings.llm_timeout,
            )

            if not isinstance(response, str) or not response.strip():
                raise LLMError(
                    f"Provider '{config.provider}' returned an empty response."
                )

            return response

        except Exception as exc:
            if _is_auth_error(exc):
                raise LLMAuthenticationError(
                    f"Authentication failed for provider "
                    f"'{config.provider}'. Check its API key and permissions."
                ) from exc
            if isinstance(exc, LLMError):
                raise

            last_error = exc

            if (
                attempt >= settings.llm_max_retries
                or not _is_retryable_error(exc)
            ):
                break

            delay = min(
                settings.llm_retry_backoff * (2 ** attempt),
                settings.llm_retry_max_backoff,
            )

            delay *= random.uniform(0.8, 1.2)

            logger.warning(
                "Temporary LLM failure from %s; retry %d/%d in %.2fs",
                config.provider,
                attempt + 1,
                settings.llm_max_retries,
                delay,
            )

            await asyncio.sleep(delay)

    raise LLMError(
        f"LLM request failed for provider '{config.provider}' "
        f"after {settings.llm_max_retries + 1} attempts: "
        f"{type(last_error).__name__}"
    ) from last_error

JSON_CORRECTION_ATTEMPTS = 1

async def complete_json(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    required_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Generate and parse a JSON object, with one format correction attempt."""

    json_system = (
        "You must return a valid JSON object. "
        "Do not return arrays. "
        "Do not include Markdown code fences or explanations."
    )

    if system:
        json_system = f"{system}\n\n{json_system}"

    current_prompt = prompt

    for attempt in range(JSON_CORRECTION_ATTEMPTS + 1):
        response = await complete(
            prompt=current_prompt,
            system=json_system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        print(
            f"\nDEBUG LLM JSON response (attempt {attempt + 1}):\n"
            f"{response[:3000]}\n"
        )

        try:
            return _parse_json_object(
                response,
                required_keys=required_keys,
            )

        except LLMError as exc:
            print(
                "DEBUG JSON parsing failed:",
                repr(exc),
            )
            if attempt >= JSON_CORRECTION_ATTEMPTS:
                raise

            current_prompt = (
                f"{prompt}\n\n"
                "Your previous response did not satisfy the JSON contract.\n"
                f"Validation error: {exc}\n"
                f"Previous response:\n{response[:6000]}\n\n"
                "Return only a corrected JSON object. "
                f"Required top-level fields: "
                f"{sorted(required_keys or set())}."
            )

    raise LLMError("Failed to generate valid JSON.")


def _parse_json_object(
    response: str,
    required_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Parse a JSON object from plain text, Markdown, or explanatory text."""

    if not isinstance(response, str) or not response.strip():
        raise LLMError("The model returned an empty response.")

    text = response.strip()
    decoder = json.JSONDecoder()

    # 1. Try parsing the entire response as plain JSON.
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = None
    else:
        if not isinstance(result, dict):
            raise LLMError("The model response must be a JSON object.")

        return _validate_json_keys(result, required_keys)

    # 2. Try extracting JSON from Markdown code fences.
    fenced_blocks = re.findall(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    for block in fenced_blocks:
        try:
            result = json.loads(block.strip())
        except json.JSONDecodeError:
            continue

        if not isinstance(result, dict):
            raise LLMError("The model response must be a JSON object.")

        return _validate_json_keys(result, required_keys)

    # 3. Extract a JSON object embedded in explanatory text.
    for match in re.finditer(r"\{", text):
        start = match.start()

        # Do not extract dictionaries nested inside a JSON array.
        prefix = text[:start]
        if prefix.count("[") > prefix.count("]"):
            continue

        try:
            result, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue

        if isinstance(result, dict):
            return _validate_json_keys(result, required_keys)

    raise LLMError("The model returned invalid JSON.")


def _validate_json_keys(
    result: dict[str, Any],
    required_keys: set[str] | None,
) -> dict[str, Any]:
    """Validate required fields in a parsed JSON object."""

    if required_keys:
        missing = required_keys - result.keys()

        if missing:
            raise LLMError(
                f"JSON response is missing required fields: "
                f"{', '.join(sorted(missing))}"
            )

    return result

async def _call_ollama(
    config: ModelConfig,
    prompt: str,
    system: str | None,
    temperature: float,
    max_tokens: int,
) -> str:
    """Generate a response through the local Ollama API."""

    url = (
        settings.ollama_base_url.rstrip("/")
        + "/api/chat"
    )

    messages = []

    if system:
        messages.append({
            "role": "system",
            "content": system,
        })

    messages.append({
        "role": "user",
        "content": prompt,
    })

    payload = {
        "model": config.model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    print("DEBUG Ollama num_predict:", max_tokens)

    timeout = httpx.Timeout(settings.llm_timeout)

    async with httpx.AsyncClient(
        timeout=timeout
    ) as client:
        response = await client.post(
            url,
            json=payload,
        )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            print("DEBUG Ollama HTTP status:", exc.response.status_code)
            print("DEBUG Ollama HTTP body:", exc.response.text)
            raise

        data = response.json()
        print("DEBUG Ollama model:", config.model)
        print("DEBUG Ollama done_reason:", data.get("done_reason"))
        print("DEBUG Ollama done:", data.get("done"))
        print(
            "DEBUG Ollama prompt_eval_count:",
            data.get("prompt_eval_count"),
        )
        print(
            "DEBUG Ollama eval_count:",
            data.get("eval_count"),
        )

    content = data.get("message", {}).get("content")

    if not isinstance(content, str) or not content:
        raise LLMError(
            "Ollama returned an empty or invalid response."
        )

    return content


