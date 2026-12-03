"""Tests for blink detection, recording, and eye tracking."""

# Test names describe their behavior; a few tests inspect internals to verify
# locking and resource lifecycle behavior.
# pylint: disable=missing-function-docstring,protected-access

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import blink_recorder as blink_recorder_module
import eye_tracker as eye_tracker_module
from blink_detector import BlinkDetector
from blink_recorder import BlinkRecorder
from eye_tracker import EyeTracker, _eye_points, ensure_model, eye_aspect_ratio


def test_blink_detector_reports_no_face_and_open():
    detector = BlinkDetector()
    detector.closed_since = 1.0

    assert detector.update(None, 2.0) == ("no face", None)
    assert detector.closed_since is None
    assert detector.update(0.3, 2.1) == ("open", None)


def test_blink_detector_reports_blink_and_rejects_invalid_durations():
    detector = BlinkDetector()

    assert detector.update(0.1, 0.0) == ("close", None)
    assert detector.update(0.2, 0.1) == ("blink", 0.0)

    assert detector.update(0.1, 1.0) == ("close", None)
    assert detector.update(0.2, 1.02) == ("open", None)

    assert detector.update(0.1, 2.0) == ("close", None)
    assert detector.update(0.2, 2.5) == ("open", None)


def test_blink_detector_updates_baseline_and_drops_old_samples():
    detector = BlinkDetector()

    for index in range(10):
        detector.update(0.4, index * 0.25)

    assert detector.baseline == 0.4
    assert detector.threshold == pytest.approx(0.3)

    detector.update(0.4, 40.0)

    assert len(detector.window) == 1
    assert detector.threshold == 0.2


def test_blink_recorder_only_saves_completed_blinks():
    eye = Mock()
    collection = Mock()
    recorder = BlinkRecorder(eye, collection)
    recorder.blink_detector.update = Mock(return_value=("open", None))

    assert recorder.process_frame(b"frame", 5.0) == "open"
    collection.insert_one.assert_not_called()


def test_blink_recorder_saves_blink_time_in_utc():
    eye = Mock()
    collection = Mock()
    recorder = BlinkRecorder(eye, collection)
    recorder.blink_detector.update = Mock(return_value=("blink", 1_700_000_000))

    assert recorder.process_frame(b"frame", 5.0) == "blink"

    collection.insert_one.assert_called_once_with(
        {"time": datetime.fromtimestamp(1_700_000_000, tz=timezone.utc)}
    )


def test_get_collection_uses_environment_settings(monkeypatch):
    mongo_client = MagicMock()
    collection = object()
    mongo_client.__getitem__.return_value.blink_record = collection
    monkeypatch.setenv("MONGO_URI", "mongodb://example")
    monkeypatch.setenv("MONGO_DB", "test_db")
    monkeypatch.setattr(
        blink_recorder_module, "MongoClient", Mock(return_value=mongo_client)
    )

    assert blink_recorder_module.get_collection() is collection
    blink_recorder_module.MongoClient.assert_called_once_with("mongodb://example")
    mongo_client.__getitem__.assert_called_once_with("test_db")


def test_eye_aspect_ratio_and_landmark_conversion():
    points = [(0, 0), (1, 1), (3, 1), (4, 0), (3, -1), (1, -1)]
    landmarks = [
        SimpleNamespace(x=0.1, y=0.2),
        SimpleNamespace(x=0.3, y=0.4),
        SimpleNamespace(x=0.5, y=0.6),
    ]

    assert eye_aspect_ratio(points) == pytest.approx(0.5)
    assert _eye_points(landmarks, [2, 0], 10, 20) == [(5.0, 12.0), (1.0, 4.0)]


def test_eye_tracker_initializes_and_closes_landmarker(monkeypatch):
    options = object()
    landmarker = Mock()
    base_options = Mock(return_value=object())
    create_from_options = Mock(return_value=landmarker)
    image_mode = object()
    options_factory = Mock(return_value=options)
    monkeypatch.setattr(
        eye_tracker_module,
        "vision",
        SimpleNamespace(
            FaceLandmarkerOptions=options_factory,
            RunningMode=SimpleNamespace(IMAGE=image_mode),
            FaceLandmarker=SimpleNamespace(create_from_options=create_from_options),
        ),
    )
    monkeypatch.setattr(
        eye_tracker_module, "mp_python", SimpleNamespace(BaseOptions=base_options)
    )

    tracker = EyeTracker("model.task")
    assert tracker._landmarker is landmarker
    base_options.assert_called_once_with(model_asset_path="model.task")
    options_factory.assert_called_once_with(
        base_options=base_options.return_value, running_mode=image_mode, num_faces=1
    )

    with tracker as entered:
        assert entered is tracker

    landmarker.close.assert_called_once()


def _uninitialized_tracker():
    tracker = EyeTracker.__new__(EyeTracker)
    tracker._lock = threading.Lock()
    tracker._landmarker = Mock()
    return tracker


def test_eye_tracker_rejects_invalid_image(monkeypatch):
    tracker = _uninitialized_tracker()
    monkeypatch.setattr(eye_tracker_module.cv2, "imdecode", lambda *_: None)

    with pytest.raises(ValueError, match="not a valid image"):
        tracker.measure(b"invalid")


def test_eye_tracker_returns_none_when_no_face_is_detected(monkeypatch):
    tracker = _uninitialized_tracker()
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    monkeypatch.setattr(eye_tracker_module.cv2, "imdecode", lambda *_: frame)
    monkeypatch.setattr(eye_tracker_module.cv2, "cvtColor", lambda image, _: image)
    monkeypatch.setattr(eye_tracker_module.mp, "Image", Mock(return_value=object()))
    tracker._landmarker.detect.return_value = SimpleNamespace(face_landmarks=[])

    assert tracker.measure(b"image") is None


def test_eye_tracker_averages_both_eye_measurements(monkeypatch):
    tracker = _uninitialized_tracker()
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    monkeypatch.setattr(eye_tracker_module.cv2, "imdecode", lambda *_: frame)
    monkeypatch.setattr(eye_tracker_module.cv2, "cvtColor", lambda image, _: image)
    monkeypatch.setattr(eye_tracker_module.mp, "Image", Mock(return_value=object()))
    tracker._landmarker.detect.return_value = SimpleNamespace(
        face_landmarks=[[SimpleNamespace(x=0.5, y=0.5)]]
    )
    monkeypatch.setattr(eye_tracker_module, "_eye_points", Mock(side_effect=[[], []]))
    monkeypatch.setattr(
        eye_tracker_module, "eye_aspect_ratio", Mock(side_effect=[0.2, 0.4])
    )

    assert tracker.measure(b"image") == pytest.approx(0.3)


def test_ensure_model_downloads_only_when_missing(monkeypatch, tmp_path):
    model_path = tmp_path / "model.task"
    download = Mock()
    monkeypatch.setattr(eye_tracker_module.os.path, "exists", lambda _: False)
    monkeypatch.setattr(eye_tracker_module.urllib.request, "urlretrieve", download)

    assert ensure_model(str(model_path), "https://example/model") == str(model_path)
    download.assert_called_once_with("https://example/model", str(model_path))
