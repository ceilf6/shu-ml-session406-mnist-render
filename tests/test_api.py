from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health_reports_ready():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "ready"}


def test_predict_accepts_canvas_pixels():
    pixels = [0] * (280 * 280)
    for row in range(80, 220):
        for col in range(130, 150):
            pixels[row * 280 + col] = 255

    response = client.post("/api/predict", json={"pixels": pixels, "width": 280, "height": 280})

    assert response.status_code == 200
    payload = response.json()
    assert {"digit", "confidence", "probabilities", "metadata"} <= set(payload)
    assert payload["digit"] == 1
    assert isinstance(payload["digit"], int)
    assert 0 <= payload["digit"] <= 9
    assert 0.0 <= payload["confidence"] <= 1.0
    assert len(payload["probabilities"]) == 10
    assert payload["metadata"]["testAccuracy"] >= 0.98
