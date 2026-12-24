import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from agent import model as model_module
from agent.config import AgentConfigurationError, AgentSettings
from agent.model import AgentModelInitializationError


def _install_mock_chatgroq(monkeypatch: pytest.MonkeyPatch, factory: Mock) -> None:
    module = ModuleType("langchain_groq")
    module.ChatGroq = factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_groq", module)


def test_get_chat_model_uses_configured_model_key_and_zero_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "non-real-test-groq-key"
    settings = AgentSettings(
        _env_file=None,
        GROQ_API_KEY=api_key,
        GROQ_MODEL="test-model-name",
    )
    chat_model = object()
    chat_groq = Mock(return_value=chat_model)
    _install_mock_chatgroq(monkeypatch, chat_groq)
    monkeypatch.setattr(model_module, "get_settings", lambda: settings)

    result = model_module.get_chat_model()

    assert result is chat_model
    chat_groq.assert_called_once_with(
        model="test-model-name",
        api_key=api_key,
        temperature=0,
    )
    assert api_key not in repr(settings)
    assert api_key not in repr(result)


def test_get_chat_model_fails_safely_when_configuration_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "non-real-missing-config-key"

    def missing_settings() -> AgentSettings:
        raise AgentConfigurationError("Required settings are missing")

    monkeypatch.setattr(model_module, "get_settings", missing_settings)

    with pytest.raises(AgentModelInitializationError) as error:
        model_module.get_chat_model()

    assert api_key not in str(error.value)
    assert api_key not in repr(error.value)
    assert error.value.__cause__ is None


def test_get_chat_model_hides_provider_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "non-real-provider-error-key"
    settings = AgentSettings(
        _env_file=None,
        GROQ_API_KEY=api_key,
        GROQ_MODEL="test-model-name",
    )

    def provider_failure(**kwargs: object) -> None:
        raise ValueError(f"provider rejected key {kwargs['api_key']}")

    chat_groq = Mock(side_effect=provider_failure)
    _install_mock_chatgroq(monkeypatch, chat_groq)
    monkeypatch.setattr(model_module, "get_settings", lambda: settings)

    with pytest.raises(AgentModelInitializationError) as error:
        model_module.get_chat_model()

    assert api_key not in str(error.value)
    assert api_key not in repr(error.value)
    assert error.value.__cause__ is None
