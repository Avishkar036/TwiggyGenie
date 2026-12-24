"""Lazy factory for a Groq-backed LangChain chat model."""

from typing import Any

from agent.config import get_settings


class AgentModelInitializationError(RuntimeError):
    """Safe error raised when the configured chat model cannot be initialized."""


def get_chat_model() -> Any:
    """Build a deterministic ChatGroq instance without contacting the API."""
    try:
        settings = get_settings()
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key.get_secret_value(),
            temperature=0,
        )
    except Exception:
        # Provider and validation exceptions may include constructor inputs. Keep them
        # out of the user-facing exception and suppress the original traceback context.
        raise AgentModelInitializationError(
            "Groq chat model could not be initialized; check agent configuration."
        ) from None
