
from atlas.app import llm
import httpx
import asyncio

def test_demo_mode_when_no_provider_is_available(monkeypatch):
    monkeypatch.setattr(
        llm.settings,
        "llm_provider",
        "auto",
    )

    monkeypatch.setattr(
        llm.settings,
        "provider_order",
        "anthropic,cerebras,gemini,groq,ollama",
    )

    monkeypatch.setattr(
        llm,
        "_get_api_key",
        lambda name: "",
    )

    monkeypatch.setattr(
        llm,
        "_check_ollama",
        lambda: False,
    )

    llm.reset_provider_cache()

    config = llm.detect_provider()

    assert config.provider == "demo"
    assert config.model == "demo"
    assert config.demo is True


def test_provider_selection_is_cached(monkeypatch):
    monkeypatch.setattr(
        llm.settings,
        "llm_provider",
        "auto",
    )

    monkeypatch.setattr(
        llm.settings,
        "provider_order",
        "anthropic,cerebras",
    )

    monkeypatch.setattr(
        llm,
        "_get_api_key",
        lambda name: "fake-key" if name == "cerebras" else "",
    )

    llm.reset_provider_cache()

    first = llm.detect_provider()

    monkeypatch.setattr(
        llm,
        "_get_api_key",
        lambda name: "",
    )

    second = llm.detect_provider()

    assert first.provider == "cerebras"
    assert second.provider == "cerebras"


def test_provider_helpers(monkeypatch):
    monkeypatch.setattr(
        llm.settings,
        "llm_provider",
        "auto",
    )

    monkeypatch.setattr(
        llm,
        "provider_order",
        "cerebras",
        raising=False,
    ) if False else None

    monkeypatch.setattr(
        llm,
        "_detect_provider_uncached",
        lambda: llm.ModelConfig(
            provider="cerebras",
            model="test-model",
        ),
    )

    llm.reset_provider_cache()

    assert llm.provider() == "cerebras"
    assert llm.is_demo() is False
    assert llm.model_name() == "test-model"
    

import pytest
from types import SimpleNamespace


@pytest.mark.asyncio
async def test_openai_compatible_call(monkeypatch):
    """Test the OpenAI-compatible provider call."""

    config = llm.ModelConfig(
        provider="cerebras",
        model="test-model",
    )

    async def fake_call(
        client,
        config,
        prompt,
        system,
        temperature,
        max_tokens,
    ):
        assert config.provider == "cerebras"
        assert config.model == "test-model"
        assert prompt == "Hello"
        assert system == "You are helpful."
        return "Hello from mock."

    monkeypatch.setattr(
        llm,
        "_call_openai_compatible",
        fake_call,
    )

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(
        llm,
        "_get_client",
        lambda name: FakeClient(),
    )

    result = await llm._complete_once(
        config=config,
        prompt="Hello",
        system="You are helpful.",
        temperature=0.7,
        max_tokens=100,
    )

    assert result == "Hello from mock."


@pytest.mark.asyncio
async def test_complete_json(monkeypatch):
    """Test JSON response parsing."""

    async def fake_complete(**kwargs):
        return '{"status": "success", "count": 3}'

    monkeypatch.setattr(
        llm,
        "complete",
        fake_complete,
    )

    result = await llm.complete_json(
        prompt="Return a JSON object."
    )

    assert result == {
        "status": "success",
        "count": 3,
    }


@pytest.mark.asyncio
async def test_complete_json_rejects_invalid_json(monkeypatch):
    """Test invalid JSON handling."""

    async def fake_complete(**kwargs):
        return "This is not JSON."

    monkeypatch.setattr(
        llm,
        "complete",
        fake_complete,
    )

    with pytest.raises(llm.LLMError):
        await llm.complete_json(
            prompt="Return JSON."
        )


@pytest.mark.asyncio
async def test_anthropic_call(monkeypatch):
    """Test the Anthropic provider adapter."""

    config = llm.ModelConfig(
        provider="anthropic",
        model="test-claude-model",
    )

    async def fake_call(
        client,
        config,
        prompt,
        system,
        temperature,
        max_tokens,
    ):
        assert config.provider == "anthropic"
        assert config.model == "test-claude-model"
        assert prompt == "Explain Python."
        return "Anthropic mock response."

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    monkeypatch.setattr(
        llm,
        "_get_client",
        lambda name: FakeClient(),
    )

    monkeypatch.setattr(
        llm,
        "_call_anthropic",
        fake_call,
    )

    result = await llm._complete_once(
        config=config,
        prompt="Explain Python.",
        system=None,
        temperature=0.7,
        max_tokens=100,
    )

    assert result == "Anthropic mock response."


@pytest.mark.asyncio
async def test_complete_retries_temporary_errors(monkeypatch):
    """Test bounded retries for temporary provider failures."""

    config = llm.ModelConfig(
        provider="cerebras",
        model="test-model",
    )

    monkeypatch.setattr(
        llm,
        "initialize_llm",
        lambda: config,
    )

    monkeypatch.setattr(
        llm.settings,
        "llm_max_retries",
        2,
    )

    monkeypatch.setattr(
        llm.settings,
        "llm_timeout",
        5.0,
    )

    monkeypatch.setattr(
        llm,
        "_is_retryable_error",
        lambda exc: True,
    )

    monkeypatch.setattr(
        llm,
        "_is_auth_error",
        lambda exc: False,
    )

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1

        if calls < 3:
            raise RuntimeError("Temporary server error")

        return "Success"

    async def fake_sleep(delay):
        pass

    monkeypatch.setattr(
        llm,
        "_complete_once",
        fake_complete_once,
    )

    monkeypatch.setattr(
        llm.asyncio,
        "sleep",
        fake_sleep,
    )

    result = await llm.complete("Hello")

    assert result == "Success"
    assert calls == 3


@pytest.mark.asyncio
async def test_complete_does_not_retry_auth_errors(monkeypatch):
    """Test that authentication errors fail immediately."""

    config = llm.ModelConfig(
        provider="cerebras",
        model="test-model",
    )

    monkeypatch.setattr(
        llm,
        "initialize_llm",
        lambda: config,
    )

    monkeypatch.setattr(
        llm.settings,
        "llm_max_retries",
        2,
    )

    monkeypatch.setattr(
        llm,
        "_is_auth_error",
        lambda exc: True,
    )

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise RuntimeError("Authentication failed")

    monkeypatch.setattr(
        llm,
        "_complete_once",
        fake_complete_once,
    )

    with pytest.raises(llm.LLMAuthenticationError):
        await llm.complete("Hello")

    assert calls == 1
    

@pytest.mark.asyncio
async def test_ollama_call(monkeypatch):
    """Test the Ollama HTTP adapter."""

    config = llm.ModelConfig(
        provider="ollama",
        model="llama3.2:latest",
    )

    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "message": {
                    "content": "Hello from Ollama."
                }
            }

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured["timeout"] = kwargs["timeout"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            captured["url"] = url
            captured["payload"] = json
            return FakeResponse()

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    result = await llm._call_ollama(
        config=config,
        prompt="Hello",
        system="You are helpful.",
        temperature=0.5,
        max_tokens=100,
    )

    assert result == "Hello from Ollama."

    assert captured["url"].endswith("/api/chat")

    assert captured["payload"]["model"] == "llama3.2:latest"

    assert captured["payload"]["messages"][0]["role"] == "system"

    assert captured["payload"]["messages"][1]["content"] == "Hello"


@pytest.mark.asyncio
async def test_ollama_rejects_empty_response(monkeypatch):
    """Test invalid Ollama response handling."""

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": ""}}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json):
            return FakeResponse()

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    config = llm.ModelConfig(
        provider="ollama",
        model="llama3.2:latest",
    )

    with pytest.raises(llm.LLMError):
        await llm._call_ollama(
            config=config,
            prompt="Hello",
            system=None,
            temperature=0.7,
            max_tokens=100,
        )

@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500, 502, 503])
async def test_http_retryable_status_codes(status_code):
    """429 and 5xx responses should be retryable."""

    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(
        status_code,
        request=request,
    )
    error = httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=request,
        response=response,
    )

    assert llm._is_retryable_error(error) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 404, 422])
async def test_http_client_errors_are_not_retryable(status_code):
    """4xx client errors other than 429 should not be retried."""

    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(
        status_code,
        request=request,
    )
    error = httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=request,
        response=response,
    )

    assert llm._is_retryable_error(error) is False
    

@pytest.mark.parametrize("status_code", [401, 403])
def test_authentication_error_detection(status_code):
    """401 and 403 should be recognized as authentication errors."""

    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(
        status_code,
        request=request,
    )
    error = httpx.HTTPStatusError(
        f"HTTP {status_code}",
        request=request,
        response=response,
    )

    assert llm._is_auth_error(error) is True
    assert llm._is_retryable_error(error) is False
    

@pytest.mark.asyncio
async def test_complete_retries_timeout(monkeypatch):
    """Timeout errors should be retried a bounded number of times."""

    config = llm.ModelConfig(
        provider="cerebras",
        model="test-model",
    )

    monkeypatch.setattr(llm, "initialize_llm", lambda: config)
    monkeypatch.setattr(llm.settings, "llm_max_retries", 2)
    monkeypatch.setattr(llm.settings, "llm_timeout", 5.0)
    monkeypatch.setattr(llm.settings, "llm_retry_backoff", 0.01)

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise asyncio.TimeoutError()

    async def fake_sleep(delay):
        pass

    monkeypatch.setattr(llm, "_complete_once", fake_complete_once)
    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)

    with pytest.raises(llm.LLMError):
        await llm.complete("Hello")

    assert calls == 3
    

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        '{"status": "completed", "score": 85}',
        '```json\n{"status": "completed", "score": 85}\n```',
        'Here is the result: {"status": "completed", "score": 85} Task passed.',
    ],
)
async def test_complete_json_supports_multiple_formats(
    monkeypatch,
    response,
):
    async def fake_complete(*args, **kwargs):
        return response

    monkeypatch.setattr(llm, "complete", fake_complete)

    result = await llm.complete_json(
        "Verify task",
        required_keys={"status", "score"},
    )

    assert result == {
        "status": "completed",
        "score": 85,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "not valid JSON",
        '[{"status": "completed"}]',
        '{"status": "completed"}',
    ],
)
async def test_complete_json_rejects_invalid_responses(
    monkeypatch,
    response,
):
    async def fake_complete(*args, **kwargs):
        return response

    monkeypatch.setattr(llm, "complete", fake_complete)

    with pytest.raises(llm.LLMError):
        await llm.complete_json(
            "Verify task",
            required_keys={"status", "score"},
        )


@pytest.mark.asyncio
async def test_complete_json_rejects_array(monkeypatch):
    async def fake_complete(*args, **kwargs):
        return '[{"status": "completed"}]'

    monkeypatch.setattr(llm, "complete", fake_complete)

    with pytest.raises(llm.LLMError, match="JSON object"):
        await llm.complete_json("Verify task")


@pytest.mark.asyncio
async def test_complete_json_rejects_missing_required_keys(monkeypatch):
    async def fake_complete(*args, **kwargs):
        return '{"status": "completed"}'

    monkeypatch.setattr(llm, "complete", fake_complete)

    with pytest.raises(llm.LLMError, match="missing required fields"):
        await llm.complete_json(
            "Verify task",
            required_keys={"status", "score"},
        )


@pytest.mark.asyncio
async def test_complete_json_corrects_invalid_response(monkeypatch):
    """Test one correction attempt when required JSON keys are missing."""

    responses = [
        '{"message": "missing code"}',
        '{"code": "print(1 + 1)"}',
    ]

    prompts = []

    async def fake_complete(**kwargs):
        prompts.append(kwargs["prompt"])
        return responses.pop(0)

    monkeypatch.setattr(llm, "complete", fake_complete)

    result = await llm.complete_json(
        prompt="Generate Python code.",
        required_keys={"code"},
    )

    assert result == {"code": "print(1 + 1)"}
    assert len(prompts) == 2
    assert "previous response" in prompts[1].lower()
    assert "missing code" in prompts[1]


@pytest.mark.asyncio
async def test_complete_json_stops_after_one_correction(monkeypatch):
    """Test that JSON correction stops after one retry."""

    calls = 0

    async def fake_complete(**kwargs):
        nonlocal calls
        calls += 1
        return '{"message": "still missing code"}'

    monkeypatch.setattr(llm, "complete", fake_complete)

    with pytest.raises(llm.LLMError, match="missing required fields"):
        await llm.complete_json(
            prompt="Generate Python code.",
            required_keys={"code"},
        )

    assert calls == 2


