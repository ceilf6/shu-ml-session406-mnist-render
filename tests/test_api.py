from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_reports_ready():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "ready"}


def test_predict_accepts_canvas_pixels():
    pixels = [0] * 784
    for row in range(8, 22):
        pixels[row * 28 + 13] = 255
        pixels[row * 28 + 14] = 255

    response = client.post("/api/predict", json={"pixels": pixels})

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"digit", "confidence", "probabilities"}
    assert isinstance(payload["digit"], int)
    assert 0 <= payload["digit"] <= 9
    assert 0.0 <= payload["confidence"] <= 1.0
    assert len(payload["probabilities"]) == 10
