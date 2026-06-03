from __future__ import annotations

import json
import math
from pathlib import Path


MODEL_PATH = Path(__file__).with_name("digit-model.json")


class DenseDigitModel:
    def __init__(self, payload: dict[str, object]) -> None:
        self.labels = [int(label) for label in payload["labels"]]
        self.scaler = payload["scaler"]
        self.layers = payload["layers"]
        self.metadata = payload.get("metadata", {})

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "DenseDigitModel":
        with path.open("r", encoding="utf-8") as model_file:
            return cls(json.load(model_file))

    def predict(self, pixels: list[float], width: int = 28, height: int = 28) -> dict[str, object]:
        normalized_source = normalize_pixels(pixels, width, height)
        features = normalize_digit_image(normalized_source, width, height)
        predictions = predict_dense_network(self, features)
        best = predictions[0]

        return {
            "digit": best["digit"],
            "confidence": round(best["probability"], 6),
            "probabilities": [
                {"digit": entry["digit"], "probability": round(entry["probability"], 6)}
                for entry in sorted(predictions, key=lambda item: item["digit"])
            ],
            "metadata": self.metadata,
        }


def normalize_pixels(pixels: list[float], width: int, height: int) -> list[float]:
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    if len(pixels) != width * height:
        raise ValueError("Pixel count must equal width multiplied by height.")

    max_value = max(pixels) if pixels else 0
    scale = 255.0 if max_value > 1 else 1.0
    return [min(1.0, max(0.0, float(value) / scale)) for value in pixels]


def standardize_features(features: list[float], scaler: dict[str, list[float]]) -> list[float]:
    return [
        (value - scaler["mean"][index]) / (scaler["scale"][index] or 1.0)
        for index, value in enumerate(features)
    ]


def predict_dense_network(model: DenseDigitModel, raw_features: list[float]) -> list[dict[str, float | int]]:
    activations = standardize_features(raw_features, model.scaler)

    for layer in model.layers:
        next_activations = []
        for output_index, weights in enumerate(layer["weights"]):
            weighted = sum(weight * activations[input_index] for input_index, weight in enumerate(weights))
            weighted += layer["biases"][output_index]
            next_activations.append(max(0.0, weighted) if layer["activation"] == "relu" else weighted)
        activations = next_activations

    probabilities = softmax(activations)
    return sorted(
        [
            {"digit": int(model.labels[index]), "probability": probability}
            for index, probability in enumerate(probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )


def softmax(logits: list[float]) -> list[float]:
    max_logit = max(logits)
    exps = [math.exp(logit - max_logit) for logit in logits]
    total = sum(exps)
    return [value / total for value in exps]


def normalize_digit_image(
    source: list[float],
    source_width: int,
    source_height: int,
    *,
    target_width: int = 28,
    target_height: int = 28,
    inner_size: int = 20,
    threshold: float = 0.08,
) -> list[float]:
    empty = [0.0] * (target_width * target_height)
    min_x = source_width
    min_y = source_height
    max_x = -1
    max_y = -1

    for y in range(source_height):
        for x in range(source_width):
            value = source[y * source_width + x]
            if value > threshold:
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)

    if max_x < min_x or max_y < min_y:
        return empty

    crop_width = max_x - min_x + 1
    crop_height = max_y - min_y + 1
    scale = min(inner_size / crop_width, inner_size / crop_height)
    scaled_width = max(1, round(crop_width * scale))
    scaled_height = max(1, round(crop_height * scale))
    offset_x = (target_width - scaled_width) // 2
    offset_y = (target_height - scaled_height) // 2
    centered = empty.copy()

    for y in range(scaled_height):
        for x in range(scaled_width):
            source_x = min_x + ((x + 0.5) / scaled_width) * crop_width - 0.5
            source_y = min_y + ((y + 0.5) / scaled_height) * crop_height - 0.5
            centered[(offset_y + y) * target_width + offset_x + x] = sample_bilinear(
                source,
                source_width,
                source_height,
                source_x,
                source_y,
            )

    mass = sum(centered)
    if not mass:
        return empty

    total_x = sum((index % target_width) * value for index, value in enumerate(centered))
    total_y = sum((index // target_width) * value for index, value in enumerate(centered))
    center_x = (target_width - 1) / 2
    center_y = (target_height - 1) / 2
    shift_x = round(center_x - total_x / mass)
    shift_y = round(center_y - total_y / mass)
    shifted = empty.copy()

    for index, value in enumerate(centered):
        if not value:
            continue
        x = (index % target_width) + shift_x
        y = (index // target_width) + shift_y
        if 0 <= x < target_width and 0 <= y < target_height:
            shifted[y * target_width + x] = max(shifted[y * target_width + x], value)

    return shifted


def sample_bilinear(source: list[float], width: int, height: int, x: float, y: float) -> float:
    clamped_x = max(0.0, min(width - 1, x))
    clamped_y = max(0.0, min(height - 1, y))
    x0 = math.floor(clamped_x)
    y0 = math.floor(clamped_y)
    x1 = min(width - 1, x0 + 1)
    y1 = min(height - 1, y0 + 1)
    dx = clamped_x - x0
    dy = clamped_y - y0

    top = source[y0 * width + x0] * (1 - dx) + source[y0 * width + x1] * dx
    bottom = source[y1 * width + x0] * (1 - dx) + source[y1 * width + x1] * dx
    return top * (1 - dy) + bottom * dy
