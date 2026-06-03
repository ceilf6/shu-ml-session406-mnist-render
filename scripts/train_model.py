from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def train_prototypes(csv_path: Path) -> dict[str, object]:
    sums = {digit: [0.0] * 784 for digit in range(10)}
    counts = {digit: 0 for digit in range(10)}

    with csv_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.reader(csv_file)
        next(reader)
        for row in reader:
            digit = int(row[0])
            pixels = [float(value) / 255.0 for value in row[1:]]
            counts[digit] += 1
            sums[digit] = [total + pixel for total, pixel in zip(sums[digit], pixels)]

    prototypes = {
        str(digit): [round(value / counts[digit], 6) for value in sums[digit]]
        for digit in range(10)
    }
    return {"model": "nearest_digit_prototype", "image_size": 28, "prototypes": prototypes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path, default=Path("app/mnist-prototypes.json"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(train_prototypes(args.csv_path), separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
