# Session 406 MNIST Render App

This repository completes `session-406-2`: a real FastAPI backend for MNIST digit prediction, deployed as one standalone Render web service.

## Stack

- FastAPI backend
- Uvicorn server
- Browser canvas frontend served by the backend
- JSON model artifact migrated from the optimized session app: a two-hidden-layer ReLU classifier with 0.9826 test accuracy
- Backend-side canvas preprocessing: crop, scale to a 20 by 20 box, and center in a 28 by 28 MNIST frame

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

The request accepts grayscale pixels plus `width` and `height`. The backend normalizes handwritten canvas input before inference.

## Render

Render uses `render.yaml`:

- Build: `pip install -r requirements.txt`
- Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
