"""Tests for the Flask game API."""

# Pytest fixtures are injected by name and test functions are self-describing.
# pylint: disable=missing-function-docstring,redefined-outer-name

import io
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, Mock

import pytest
import requests
from bson import ObjectId

import app as web_app


@pytest.fixture
def api(monkeypatch):
    database = MagicMock()
    monkeypatch.setattr(web_app, "db", database)
    return web_app.app.test_client(), database


def test_index_and_game_lookup(api):
    client, database = api
    game_id = ObjectId()
    game = {"_id": game_id}
    database.games.find_one.return_value = game

    assert client.get("/").status_code == 200
    assert b'id="leaderboard"' in client.get("/").data
    assert web_app.find_running_game(str(game_id)) == game
    assert web_app.find_running_game("invalid") is None


@pytest.mark.parametrize(
    "payload", [None, "bad", {}, {"player_name": ""}, {"player_name": 5}]
)
def test_create_game_rejects_invalid_name(api, payload):
    client, _ = api
    assert client.post("/api/games", json=payload).status_code == 400


@pytest.mark.parametrize("reset_fails", [False, True])
def test_create_game_saves_trimmed_name(api, monkeypatch, reset_fails):
    client, database = api
    game_id = ObjectId()
    database.games.insert_one.return_value.inserted_id = game_id
    reset = Mock()
    if reset_fails:
        reset.side_effect = requests.Timeout("offline")
    monkeypatch.setattr(web_app.requests, "post", reset)

    response = client.post("/api/games", json={"player_name": " " + "A" * 35 + " "})

    assert response.status_code == 201
    assert response.json == {"game_id": str(game_id)}
    assert database.games.insert_one.call_args.args[0]["player_name"] == "A" * 30


def _game(game_id, **updates):
    return {
        "_id": game_id,
        "status": "running",
        "last_t_ms": None,
        "clock_zero_at": None,
        "close_started_ms": None,
        **updates,
    }


def _post_frame(client, game_id, t_ms=0, image=True):
    data = {"t_ms": str(t_ms)} if t_ms is not None else {}
    if image:
        data["image"] = (io.BytesIO(b"frame"), "frame.jpg")
    return client.post(f"/api/games/{game_id}/frames", data=data)


def test_upload_frame_rejects_missing_game_or_frame(api):
    client, database = api
    game_id = ObjectId()
    database.games.find_one.return_value = None
    assert _post_frame(client, game_id).status_code == 404

    database.games.find_one.return_value = _game(game_id)
    assert (
        _post_frame(client, game_id, image=False).json["error"] == "image is required"
    )
    assert (
        _post_frame(client, game_id, t_ms=None).json["error"]
        == "t_ms must be an integer"
    )


def test_upload_frame_abandons_late_first_frame(api):
    client, database = api
    game_id = ObjectId()
    database.games.find_one.return_value = _game(game_id)

    response = _post_frame(client, game_id, t_ms=web_app.CLOCK_SLACK + 1)

    assert response.status_code == 400
    assert database.games.update_one.call_args.args[1]["$set"]["status"] == "abandoned"


def test_upload_frame_handles_ml_error(api, monkeypatch):
    client, database = api
    game_id = ObjectId()
    database.games.find_one.return_value = _game(game_id)
    monkeypatch.setattr(web_app, "ask_ml", Mock(side_effect=ValueError("bad state")))

    assert _post_frame(client, game_id).status_code == 502


def test_upload_frame_updates_running_game(api, monkeypatch):
    client, database = api
    game_id = ObjectId()
    database.games.find_one.return_value = _game(game_id)
    database.games.update_one.return_value.matched_count = 1
    monkeypatch.setattr(web_app, "ask_ml", Mock(return_value="open"))

    response = _post_frame(client, game_id)

    assert response.json == {"state": "open", "status": "running", "duration_ms": None}
    assert database.games.update_one.call_args.args[1]["$set"]["last_t_ms"] == 0


def test_upload_frame_finishes_on_blink(api, monkeypatch):
    client, database = api
    game_id = ObjectId()
    now = datetime.now(timezone.utc)
    database.games.find_one.return_value = _game(
        game_id, last_t_ms=100, clock_zero_at=now - timedelta(milliseconds=100)
    )
    database.games.update_one.return_value.matched_count = 1
    monkeypatch.setattr(web_app, "ask_ml", Mock(return_value="blink"))

    assert _post_frame(client, game_id, 200).json["status"] == "finished"


def test_upload_frame_finishes_at_limit_without_ml(api, monkeypatch):
    client, database = api
    game_id = ObjectId()
    now = datetime.now(timezone.utc)
    database.games.find_one.return_value = _game(
        game_id,
        last_t_ms=web_app.MAX_GAME - 100,
        clock_zero_at=now - timedelta(milliseconds=web_app.MAX_GAME),
    )
    database.games.update_one.return_value.matched_count = 1
    ask_ml = Mock()
    monkeypatch.setattr(web_app, "ask_ml", ask_ml)

    assert (
        _post_frame(client, game_id, web_app.MAX_GAME).json["duration_ms"]
        == web_app.MAX_GAME
    )
    ask_ml.assert_not_called()


def test_upload_frame_detects_concurrent_update(api, monkeypatch):
    client, database = api
    game_id = ObjectId()
    database.games.find_one.return_value = _game(game_id)
    database.games.update_one.return_value.matched_count = 0
    monkeypatch.setattr(web_app, "ask_ml", Mock(return_value="open"))

    assert _post_frame(client, game_id).status_code == 409


def test_leaderboard_returns_top_games(api):
    client, database = api
    cursor = MagicMock()
    cursor.sort.return_value = cursor
    cursor.limit.return_value = [{"player_name": "Alice", "duration_ms": 1234}]
    database.games.find.return_value = cursor

    response = client.get("/api/leaderboard")

    assert response.status_code == 200
    assert response.json[0]["player_name"] == "Alice"
