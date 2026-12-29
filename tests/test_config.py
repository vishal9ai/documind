from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm


def test_defaults(settings):
    assert settings.app_name == "DocuMind"
    assert settings.llm_model == "openai/gpt-oss-20b"
    assert settings.temperature == 0.0
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("TEMPERATURE", "0.5")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "openai/gpt-oss-20b"
    assert settings.temperature == 0.5
    assert settings.groq_api_key.get_secret_value() == "gsk-test"
    assert settings.hf_token.get_secret_value() == "hf-test"


def test_bad_values_fail_early(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "very hot")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_provider_tokens_are_hidden_when_printed(settings):
    assert "gsk-test" not in str(settings)
    assert "hf-test" not in str(settings)
    assert "gsk-test" not in repr(settings.groq_api_key)
    assert "hf-test" not in repr(settings.hf_token)


def test_get_llm_uses_settings(settings):
    llm = get_llm(settings)  # builds the client only; no API call is made
    assert llm.model_name == settings.llm_model
    assert llm.temperature == settings.temperature


def test_get_embeddings_uses_hugging_face_settings(settings, monkeypatch):
    factory = Mock(return_value=object())
    monkeypatch.setattr("app.providers.embeddings.HuggingFaceEmbeddings", factory)

    embeddings = get_embeddings(settings)

    assert embeddings is factory.return_value
    factory.assert_called_once_with(
        model_name=settings.embedding_model,
        model_kwargs={"token": "hf-test-not-a-real-token"},
    )


@pytest.mark.parametrize("token", [None, "", "   "])
def test_get_embeddings_allows_missing_hugging_face_token(token, monkeypatch):
    factory = Mock(return_value=object())
    monkeypatch.setattr("app.providers.embeddings.HuggingFaceEmbeddings", factory)

    get_embeddings(Settings(_env_file=None, hf_token=token))

    factory.assert_called_once_with(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={},
    )
