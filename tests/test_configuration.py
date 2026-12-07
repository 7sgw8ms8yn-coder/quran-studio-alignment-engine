import pytest
from fastapi.testclient import TestClient

from app.config import Settings, settings
from app.main import app
from app.services.speech_recognition_service import speech_recognizer


QURAN_MODEL = "OdyAsh/faster-whisper-base-ar-quran"


def auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_api_key_has_no_placeholder_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALIGNMENT_API_KEY", raising=False)

    assert Settings(_env_file=None).api_key is None


def test_unset_api_key_refuses_every_protected_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "api_key", None)
    client = TestClient(app)

    for headers in (
        {},
        auth_headers("development-placeholder-key"),
        auth_headers(""),
    ):
        response = client.get("/speech/model-status", headers=headers)

        assert response.status_code == 503


def test_wrong_api_key_is_rejected() -> None:
    response = TestClient(app).get(
        "/speech/model-status",
        headers=auth_headers("development-placeholder-key"),
    )

    assert response.status_code == 403


def test_whisper_model_defaults_to_quran_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WHISPER_MODEL_NAME", raising=False)

    assert Settings(_env_file=None).model_name == QURAN_MODEL


def test_whisper_model_name_setting_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WHISPER_MODEL_NAME", "example/other-model")

    assert Settings(_env_file=None).model_name == "example/other-model"


def test_recognizer_uses_configured_model() -> None:
    assert speech_recognizer.model_name == settings.model_name


def test_model_status_reports_the_configured_recognizer() -> None:
    response = TestClient(app).get(
        "/speech/model-status",
        headers=auth_headers(settings.api_key or ""),
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["model_name"] == settings.model_name
    assert payload["loaded"] is speech_recognizer.is_loaded
