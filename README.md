![Lint-free](https://github.com/software-students-fall2026/containerized-app-exercise-p4t2/actions/workflows/lint.yml/badge.svg)
![ML Client CI](https://github.com/software-students-fall2026/containerized-app-exercise-p4t2/actions/workflows/machine-learning-client.yml/badge.svg)
![Web App CI](https://github.com/software-students-fall2026/containerized-app-exercise-p4t2/actions/workflows/web-app.yml/badge.svg)

# Containerized App Exercise

Build a containerized app that uses machine learning. See [instructions](./instructions.md) for details.

## Teammates

- [Yihyun Nam](https://github.com/iindes)
- [Tyler Wu](https://github.com/uwtz)
- [Saajid Rohman](https://github.com/sar9249)
- [Xinyu Sun](https://github.com/Sinu112)

## Description

**How Long Can You Keep Your Eyes Open?**

Stare at your WebCam as long as you can!
Compete with your colleagues!

## System Arch.

The system has three subsystems, each running in its own Docker container, started together with `docker compose`.

```
Browser (webcam)
   │  one JPEG frame about every 100 ms
   ▼
web-app (Flask, port 5001 on your computer)
   │  POST /process-frame
   ▼
ml-client (Flask + MediaPipe, port 8000 inside Docker only)
   │
   ▼
mongodb (MongoDB 7, port 27017)
```

| Subsystem | Folder | What it does |
| --- | --- | --- |
| `web-app` | `web-app/` | Serves the game page and leaderboard. Receives camera frames from the browser, sends each one to the ML client, decides when the game is over, and saves game results to the `games` collection. |
| `ml-client` | `machine-learning-client/` | Receives one frame at a time, finds the face and eyes with MediaPipe, and answers with the eye state: `open`, `close`, `blink`, or `no face`. Saves the time of every detected blink to the `blink_record` collection. |
| `mongodb` | (official `mongo:7` image) | Stores the `games` and `blink_record` collections in the `blink_tracker` database. Data is kept in the Docker volume `mongodb-data`. |

## Prerequisites
- Install Docker Desktop.
- A WebCam
- Browser (Chrome, Chromium-Based Browser, Firefox or Safari) that has camera access

## Config.

**No configuration is needed to run with Docker Compose.** `docker-compose.yml` already sets every environment variable, so there is no `.env` file and no secret configuration file in this project.

**No starter data is needed.** The database starts empty, and the leaderboard fills up as people play.

Environment variables (set in `docker-compose.yml`):

| Variable | Used by | Value in Docker Compose | Default when run without Docker |
| --- | --- | --- | --- |
| `MONGO_URI` | web-app, ml-client | `mongodb://mongodb:27017` | web-app: `mongodb://localhost:27017`, ml-client: `mongodb://mongodb:27017` |
| `MONGO_DB` | web-app, ml-client | `blink_tracker` | `blink_tracker` |
| `ML_URL` | web-app | `http://ml-client:8000` | `http://localhost:8000` |

Ports on your computer:

| Port | Service |
| --- | --- |
| `5001` | Web app (open http://localhost:5001) |
| `27017` | MongoDB. Stop any other MongoDB you have running first, or the containers will not start. |

## How To Run
Goto repository root:
```bash
cd containerized-app-exercise-p4t2
```
build and start all three containers:
```bash
docker compose up --build -d
```

Open [http://localhost:5001](http://localhost:5001) to use the web app. Allow
camera access when prompted.
