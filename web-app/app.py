"""flask"""

import os
from datetime import datetime, timedelta, timezone

import requests
from bson import ObjectId
from bson.errors import InvalidId
from flask import Flask, jsonify, render_template, request
from pymongo import MongoClient

ML_URL = os.environ.get("ML_URL", "http://localhost:8000")
MAX_GAME = 60000  # 60s
LONG_CLOSE = 400
CLOCK_SLACK = 2000
MAX_FRAME_GAP = 1000  # max. frame gap
MAX_NAME_LEN = 30
ML_STATES = {"open", "close", "blink"}

app = Flask(__name__)
db = MongoClient(
    os.environ.get("MONGO_URI", "mongodb://localhost:27017"), tz_aware=True
)[os.environ.get("MONGO_DB", "blink_tracker")]


def find_running_game(game_id):
    """Return running game doc. OR none"""
    try:
        return db.games.find_one({"_id": ObjectId(game_id), "status": "running"})
    except InvalidId:
        return None


def check_clock(game, t_ms, now):
    """return an err. message if t_ms can't be trusted ELSE None."""
    last = game.get("last_t_ms")
    if last is not None and t_ms <= last:
        return "t_ms must keep increasing"
    if t_ms < 0:
        return None  # countdown frame bef. the game starts
    zero = game.get("clock_zero_at")
    if zero is None:
        return None if t_ms <= CLOCK_SLACK else "first frame came too late"
    elapsed_ms = (now - zero).total_seconds() * 1000
    if t_ms > elapsed_ms + CLOCK_SLACK:
        return "t_ms is ahead of the server clock"
    return None


def frame_error(game, image, t_ms, now):
    """return err. message for bad frame"""
    if image is None:
        return "image is required"
    if t_ms is None:
        return "t_ms must be an integer"
    return check_clock(game, t_ms, now)


def finished(duration_ms):
    """Fields that end the game with this score"""
    return {"status": "finished", "duration_ms": duration_ms}


def judge(game, state, t_ms):
    """judge each frame."""
    if t_ms < 0:
        return {}
    close_start = game.get("close_started_ms")
    last = game.get("last_t_ms")
    long_close = close_start is not None and t_ms - close_start >= LONG_CLOSE
    long_gap = last is not None and t_ms - last > MAX_FRAME_GAP
    if long_close or long_gap:
        return finished(last if close_start is None else close_start)
    if t_ms >= MAX_GAME:
        return finished(MAX_GAME)
    if state == "blink":
        return finished(t_ms if close_start is None else close_start)
    if state == "close":
        return {"close_started_ms": t_ms if close_start is None else close_start}
    return {"close_started_ms": None}


def ask_ml(image):
    """Send one frame to the ML client and return eye state"""
    response = requests.post(
        f"{ML_URL}/process-frame",
        files={"image": (image.filename, image.stream, image.mimetype)},
        timeout=5,
    )
    response.raise_for_status()
    data = response.json()
    state = data.get("state") if isinstance(data, dict) else None
    if state not in ML_STATES:
        raise ValueError(f"unknown eye state: {state}")
    app.logger.debug("ML say: %s", state)
    return state


@app.get("/")
def index():
    """game pg."""
    return render_template("index.html")


@app.post("/api/games")
def create_game():
    """start new game for player_name and return id"""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "no data"}), 400
    name = data.get("player_name")
    if not isinstance(name, str) or not name.strip():
        return jsonify({"error": "player_name is required"}), 400
    name = name.strip()[:MAX_NAME_LEN]

    now = datetime.now(timezone.utc)
    # if game is 'abandoned'
    db.games.update_many(
        {"status": "running"}, {"$set": {"status": "abandoned", "ended_at": now}}
    )
    try:
        requests.post(f"{ML_URL}/reset", timeout=5).raise_for_status()
    except requests.RequestException as exc:
        app.logger.warning("could not reset ML client: %s", exc)

    result = db.games.insert_one(
        {
            "player_name": name,
            "status": "running",
            "started_at": now,
            "close_started_ms": None,
        }
    )
    return jsonify({"game_id": str(result.inserted_id)}), 201


@app.post("/api/games/<game_id>/frames")
def upload_frame(game_id):
    """Pass one camera frame to the ML client and update game"""
    game = find_running_game(game_id)
    if game is None:
        return jsonify({"error": "game not found or already over"}), 404
    image = request.files.get("image")
    t_ms = request.form.get("t_ms", type=int)
    now = datetime.now(timezone.utc)
    error = frame_error(game, image, t_ms, now)
    if error:
        if error == "first frame came too late":
            db.games.update_one(
                {"_id": game["_id"]}, {"$set": {"status": "abandoned", "ended_at": now}}
            )
        return jsonify({"error": error}), 400

    state = None
    if t_ms < MAX_GAME:
        try:
            state = ask_ml(image)
        except (requests.RequestException, ValueError) as exc:
            app.logger.error("ML client failed on game %s: %s", game_id, exc)
            return jsonify({"error": "machine learning client error"}), 502

    updates = judge(game, state, t_ms)
    if t_ms >= 0:
        updates["last_t_ms"] = t_ms
        if game.get("clock_zero_at") is None:
            updates["clock_zero_at"] = now - timedelta(milliseconds=t_ms)
    if updates.get("status") == "finished":
        updates["ended_at"] = now
    if updates:
        result = db.games.update_one(
            {
                "_id": game["_id"],
                "status": "running",
                "last_t_ms": game.get("last_t_ms"),
            },
            {"$set": updates},
        )
        if result.matched_count == 0:
            return jsonify({"error": "frame arrived out of order"}), 409
    return jsonify(
        {
            "state": state,
            "status": updates.get("status", "running"),
            "duration_ms": updates.get("duration_ms"),
        }
    )


@app.get("/api/leaderboard")
def leaderboard():
    """Top 10 longest games; compare first rank if tie"""
    games = (
        db.games.find(
            {"status": "finished"}, {"_id": 0, "player_name": 1, "duration_ms": 1}
        )
        .sort([("duration_ms", -1), ("ended_at", 1)])
        .limit(10)
    )
    return jsonify(list(games))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

"""
@app.post("/api/games/<game_id>/frames")
def upload_frame2(game_id):
# Pass one camera frame to the ML client and update game
    game = find_running_game(game_id)
    if game is None:
        return jsonify({"error": "game not found or already over"}), 404
    image = request.files.get("image")
    t_ms = request.form.get("t_ms", type=int)
    now = datetime.now(timezone.utc)
    if image is None:
        error = "image is required"
    elif t_ms is None:
        error = "t_ms must be an integer"
    else:
        error = check_clock(game, t_ms, now)
    if error:
        if error == "first frame came too late":
            db.games.update_one(
                {"_id": game["_id"]}, {"$set": {"status": "abandoned", "ended_at": now}}
            )
        return jsonify({"error": error}), 400

    state = None
    if t_ms < MAX_GAME:
        try:
            state = ask_ml(image)
        except (requests.RequestException, ValueError) as exc:
            app.logger.error("ML client failed on game %s: %s", game_id, exc)
            return jsonify({"error": "machine learning client error"}), 502

    updates = judge(game, state, t_ms)
    if t_ms >= 0:
        updates["last_t_ms"] = t_ms
        if game.get("clock_zero_at") is None:
            updates["clock_zero_at"] = now - timedelta(milliseconds=t_ms)
    if updates.get("status") == "finished":
        updates["ended_at"] = now
    if updates:
        result = db.games.update_one(
            {
                "_id": game["_id"],
                "status": "running",
                "last_t_ms": game.get("last_t_ms"),
            },
            {"$set": updates},
        )
        if result.matched_count == 0:
            return jsonify({"error": "frame arrived out of order"}), 409
    return jsonify(
        {
            "state": state,
            "status": updates.get("status", "running"),
            "duration_ms": updates.get("duration_ms"),
        }
    )
"""