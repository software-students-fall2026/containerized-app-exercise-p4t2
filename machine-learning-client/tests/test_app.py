"""Tests for the Flask API endpoints."""

# Pytest fixtures are injected by name and test functions are self-describing.
# pylint: disable=missing-function-docstring,redefined-outer-name

import importlib
import io
import sys
import types
from unittest.mock import Mock

import pytest


@pytest.fixture
def api(monkeypatch):
    eye_tracker_module = types.ModuleType("eye_tracker")
    eye_tracker_module.EyeTracker = Mock(return_value=object())

    recorder = Mock()
    recorder.process_frame.return_value = "blink"
    blink_recorder_module = types.ModuleType("blink_recorder")
    blink_recorder_module.BlinkRecorder = Mock(return_value=recorder)
    blink_recorder_module.get_collection = Mock(return_value=object())

    monkeypatch.setitem(sys.modules, "eye_tracker", eye_tracker_module)
    monkeypatch.setitem(sys.modules, "blink_recorder", blink_recorder_module)
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")

    yield app_module.app.test_client(), recorder

    sys.modules.pop("app", None)


def test_health_returns_ok(api):
    client, _ = api

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json == {"status": "ok"}


def test_process_frame_requires_image(api):
    client, recorder = api

    response = client.post("/process-frame")

    assert response.status_code == 400
    assert response.json == {"error": "missing image"}
    recorder.process_frame.assert_not_called()


def test_process_frame_reports_invalid_frame(api):
    client, recorder = api
    recorder.process_frame.side_effect = ValueError("not a valid image")

    response = client.post(
        "/process-frame",
        data={"image": (io.BytesIO(b"invalid"), "frame.jpg")},
    )

    assert response.status_code == 400
    assert response.json == {"error": "not a valid image"}


def test_process_frame_returns_state(api):
    client, recorder = api

    response = client.post(
        "/process-frame",
        data={"image": (io.BytesIO(b"frame"), "frame.jpg")},
    )

    assert response.status_code == 200
    assert response.json == {"state": "blink"}
    recorder.process_frame.assert_called_once()
