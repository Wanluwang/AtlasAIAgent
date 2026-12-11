
from pathlib import Path

import pytest
from pydantic import ValidationError

from atlas.app.config import Settings, PROJECT_ROOT


def test_default_settings():

    settings = Settings(_env_file=None)

    assert settings.max_attempts == 2
    assert settings.execution_timeout == 60
    assert settings.approval_threshold == 60
    assert settings.approval_wait_timeout == 600


def test_invalid_port():

    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=99999)


def test_invalid_approval_threshold():

    with pytest.raises(ValidationError):
        Settings(_env_file=None, approval_threshold=1.5)


def test_invalid_max_attempts():

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_attempts=0)


def test_invalid_execution_timeout():

    with pytest.raises(ValidationError):
        Settings(_env_file=None, execution_timeout=0)


def test_data_directory_is_absolute():

    settings = Settings(
        _env_file=None,
        data_dir=Path("test_data"),
    )

    assert settings.data_dir.is_absolute()
    assert settings.data_dir == PROJECT_ROOT / "test_data"
    assert settings.data_dir.exists()
    assert settings.data_dir.is_dir()


def test_system_environment_overrides_default(monkeypatch):

    monkeypatch.setenv("ATLAS_PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.port == 9000



def test_default_llm_settings():

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "auto"

    assert settings.provider_order == (
        "anthropic,cerebras,gemini,groq,ollama"
    )

    assert settings.ollama_model == "llama3.2:latest"

    assert settings.llm_timeout == 30

    assert settings.llm_max_retries == 2


def test_invalid_provider():

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_provider="invalid",
        )


def test_invalid_provider_order():

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            provider_order="anthropic,invalid,ollama",
        )


def test_duplicate_provider_order():

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            provider_order="ollama,ollama",
        )


def test_invalid_llm_timeout():

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_timeout=0,
        )

def test_invalid_approval_threshold_too_low():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, approval_threshold=34)


def test_invalid_approval_threshold_too_high():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, approval_threshold=101)


def test_invalid_approval_wait_timeout():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, approval_wait_timeout=0)


def test_max_attempts_cannot_exceed_two():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_attempts=3)