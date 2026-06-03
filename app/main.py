from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.model import DigitPrototypeModel


class PredictRequest(BaseModel):
    pixels: list[float] = Field(..., min_length=784, max_length=784)


app = FastAPI(title="Session 406 MNIST Predictor", version="1.0.0")
model = DigitPrototypeModel.load()

static_dir = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "ready"}


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    try:
        return model.predict(request.pixels)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
