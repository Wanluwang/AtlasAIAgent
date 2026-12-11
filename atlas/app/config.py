
from pathlib import Path
from typing import Literal

from pydantic import (
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


# ==================================
# 1. Project Paths
# ==================================

# Assumes config.py is located at:
# Atlas/atlas/app/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


# ==================================
# 2. Application Settings
# ==================================

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        env_prefix="ATLAS_",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Atlas"
    environment: Literal["development", "production"] = "development"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    debug: bool = True

    # ==================================
    # LLM Provider Selection
    # ==================================

    llm_provider: Literal[
        "auto",
        "anthropic",
        "cerebras",
        "gemini",
        "groq",
        "ollama",
        ] = "auto"

    # Global demo mode
    demo: bool = False

    browser_demo_mode: bool = False

    provider_order: str = (
        "anthropic,cerebras,gemini,groq,ollama"
    )

    @field_validator("provider_order")
    @classmethod
    def validate_provider_order(cls, value: str) -> str:

        allowed = {
            "anthropic",
            "cerebras",
            "gemini",
            "groq",
            "ollama",
        }

        providers = [
            item.strip().lower()
            for item in value.split(",")
            if item.strip()
        ]

        if not providers:
            raise ValueError(
                "provider_order cannot be empty."
            )

        if len(providers) != len(set(providers)):
            raise ValueError(
                "provider_order cannot contain duplicates."
            )

        invalid = set(providers) - allowed

        if invalid:
            raise ValueError(
                f"Unsupported providers: {invalid}"
            )

        return ",".join(providers)

    # ==================================
    # API Keys
    # ==================================

    anthropic_api_key: SecretStr = SecretStr("")
    cerebras_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")

    # ==================================
    # Model Names
    # ==================================

    anthropic_model: str = "claude-sonnet-4-5"
    cerebras_model: str = "zai-glm-4.7"
    gemini_model: str = "gemini-3.8-flash"
    groq_model: str = "llama-3.3-70b-versatile"
    ollama_model: str = "llama3.2:latest"

    @field_validator(
        "anthropic_model",
        "cerebras_model",
        "gemini_model",
        "groq_model",
        "ollama_model",
    )
    @classmethod
    def validate_model_name(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Model name cannot be empty."
            )

        return value

    # ==================================
    # API Endpoints
    # ==================================

    cerebras_base_url: str = (
        "https://api.cerebras.ai/v1"
    )

    gemini_base_url: str = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    groq_base_url: str = (
        "https://api.groq.com/openai/v1"
    )

    ollama_base_url: str = (
        "http://127.0.0.1:11434"
    )

    # ==================================
    # Reliability Settings
    # ==================================
    
    provider_detection_timeout: float = Field(
    default=3.0,
    gt=0,
    le=30,
)

    llm_timeout: float = Field(
        default=30.0,
        gt=0,
        le=300,
    )

    llm_max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
    )

    llm_retry_backoff: float = Field(
        default=0.5,
        gt=0,
        le=10,
    )

    llm_retry_max_backoff: float = Field(
        default=8.0,
        gt=0,
        le=60,
    )
    
    provider_detection_timeout: float = Field(
        default=3.0,
        gt=0,
        le=30,
    )

    # ==================================
    # Agent Settings
    # ==================================

    max_attempts: int = Field(
        default=2,
        ge=1,
        le=2,
    )

    execution_timeout: int = Field(
        default=60,
        gt=0,
        le=300,
    )

    # ==================================
    # Human Approval
    # ==================================

    approval_threshold: int = Field(
        default=60,
        ge=35,
        le=100,
    )

    approval_wait_timeout: int = Field(
        default=600,
        gt=0,
    )

    # ==================================
    # Storage
    # ==================================

    data_dir: Path = Path("data")

    # ==================================
    # 3. Model Validation
    # ==================================

    @model_validator(mode="after")
    def validate_settings(self):

        # Validate retry backoff relationship
        if (
            self.llm_retry_backoff
            > self.llm_retry_max_backoff
        ):
            raise ValueError(
                "llm_retry_backoff cannot exceed "
                "llm_retry_max_backoff."
            )

        # Resolve data directory
        if not self.data_dir.is_absolute():
            self.data_dir = PROJECT_ROOT / self.data_dir

        self.data_dir = self.data_dir.resolve()

        try:
            self.data_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        except OSError as exc:
            raise ValueError(
                f"Cannot create data directory: {self.data_dir}"
            ) from exc

        return self


# ==================================
# 4. Global Settings Instance
# ==================================

try:
    settings = Settings()

except Exception as exc:
    raise RuntimeError(
        f"Invalid Atlas configuration: {exc}"
    ) from exc
