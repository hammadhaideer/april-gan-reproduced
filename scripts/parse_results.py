#!/usr/bin/env python3
"""Parse the sanitized APRIL-GAN result tables into a category CSV."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw"
OUTPUT = ROOT / "results" / "per_category.csv"
FIELDS = [
    "dataset", "category", "auroc_px", "f1_px", "ap_px", "aupro",
    "auroc_sp", "f1_sp", "ap_sp",
]

rows: dict[tuple[str, str], dict[str, str]] = {}

for log_path in sorted(RAW_DIR.glob("*.log")):
    text = log_path.read_text(encoding="utf-8")
    filename = log_path.name.lower()
    if "mvtec" in filename:
        dataset = "mvtec_ad"
    elif "visa" in filename:
        dataset = "visa"
    else:
        raise RuntimeError(f"Cannot infer dataset from {log_path}")

    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 8:
            continue
        category = cells[0]
        if category.lower() in {"objects", "mean"} or set(category) <= {"-", ":"}:
            continue
        try:
            values = [float(value) for value in cells[1:8]]
        except ValueError:
            continue

        row = {"dataset": dataset, "category": category}
        for field, value in zip(FIELDS[2:], values, strict=True):
            row[field] = f"{value:.1f}"
        rows[(dataset, category)] = row

expected = {"mvtec_ad": 15, "visa": 12}
counts = {
    dataset: sum(key[0] == dataset for key in rows)
    for dataset in expected
}
if counts != expected:
    raise RuntimeError(f"Unexpected category counts: {counts}; expected {expected}")

ordered = sorted(
    rows.values(),
    key=lambda row: (0 if row["dataset"] == "mvtec_ad" else 1, row["category"]),
)
with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(ordered)

print(f"Parsed {len(ordered)} category rows")
print(f"MVTec-AD: {counts['mvtec_ad']}; VisA: {counts['visa']}")
