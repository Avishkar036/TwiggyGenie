"""Environment-backed configuration for the Twiggy Genie agent foundation."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentConfigurationError(RuntimeError):
    """Safe error raised when agent configuration is absent or invalid."""


class AgentSettings(BaseSettings):
    """Required Groq settings; credentials remain masked in representations."""

    groq_api_key: SecretStr = Field(validation_alias="GROQ_API_KEY", repr=False)
    groq_model: str = Field(validation_alias="GROQ_MODEL")

    @field_validator("groq_api_key")
    @classmethod
    def require_nonempty_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("GROQ_API_KEY must not be empty")
        return value

    @field_validator("groq_model")
    @classmethod
    def require_nonempty_model(cls, value: str) -> str:
        model = value.strip()
        if not model:
            raise ValueError("GROQ_MODEL must not be empty")
        return model

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )


@lru_cache(maxsize=1)
def get_settings() -> AgentSettings:
    """Load settings or raise a generic message that cannot disclose a key."""
    try:
        return AgentSettings()
    except ValidationError:
        raise AgentConfigurationError(
            "Agent configuration is missing or invalid; set GROQ_API_KEY and GROQ_MODEL "
            "in the environment or agent/.env."
        ) from None
