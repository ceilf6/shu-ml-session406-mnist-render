from __future__ import annotations

import json
import math
from pathlib import Path


MODEL_PATH = Path(__file__).with_name("mnist-prototypes.json")


class DigitPrototypeModel:
    def __init__(self, prototypes: dict[str, list[float]]) -> None:
        self.prototypes = {int(label): vector for label, vector in prototypes.items()}

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "DigitPrototypeModel":
        with path.open("r", encoding="utf-8") as model_file:
            payload = json.load(model_file)
        return cls(payload["prototypes"])

    def predict(self, pixels: list[float]) -> dict[str, object]:
        normalized = normalize_pixels(pixels)
        distances = {
            digit: euclidean_distance(normalized, prototype)
            for digit, prototype in self.prototypes.items()
        }
        best_digit = min(distances, key=distances.get)
        probabilities = distance_probabilities(distances)

        return {
            "digit": best_digit,
            "confidence": round(probabilities[best_digit], 6),
            "probabilities": [
                {"digit": digit, "probability": round(probabilities[digit], 6)}
                for digit in range(10)
            ],
        }


def normalize_pixels(pixels: list[float]) -> list[float]:
    if len(pixels) != 784:
        raise ValueError("MNIST prediction expects exactly 784 pixels.")

    max_value = max(pixels) if pixels else 0
    scale = 255.0 if max_value > 1 else 1.0
    return [min(1.0, max(0.0, float(value) / scale)) for value in pixels]


def euclidean_distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def distance_probabilities(distances: dict[int, float]) -> dict[int, float]:
    scores = {digit: 1.0 / (distance + 1e-9) for digit, distance in distances.items()}
    total = sum(scores.values())
    return {digit: score / total for digit, score in scores.items()}
