# Session 406 MNIST Render App

This repository completes `session-406-2`: a real FastAPI backend for MNIST digit prediction, deployed as one standalone Render web service.

## Stack

- FastAPI backend
- Uvicorn server
- Browser canvas frontend served by the backend
- JSON model artifact trained from the course MNIST CSV

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>, draw a digit, and submit it to `/api/predict`.

## API

- `GET /health`
- `POST /api/predict`

```json
{
  "pixels": [0, 0, 0]
}
```

The request must contain 784 grayscale pixel values from a 28 by 28 image.

## Render

Render uses `render.yaml`:

- Build: `pip install -r requirements.txt`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
