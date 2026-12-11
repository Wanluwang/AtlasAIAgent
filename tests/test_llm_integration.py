import pytest

from atlas.app import llm


@pytest.mark.asyncio
async def test_real_ollama_inference(monkeypatch):
    monkeypatch.setattr(
        llm.settings,
        "llm_provider",
        "ollama",
    )

    llm.reset_provider_cache()

    config = llm.initialize_llm()

    assert config.provider == "ollama"
    assert config.model == "llama3.2:latest"

    response = await llm.complete(
        prompt="Explain Python in one sentence.",
        max_tokens=100,
    )

    assert isinstance(response, str)
    assert len(response.strip()) > 0

    print("\nReal Ollama response:", response)