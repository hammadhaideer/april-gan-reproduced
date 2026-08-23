#!/usr/bin/env python3
"""Verify the committed APRIL-GAN zero-shot reproduction evidence."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.5
METRICS = (
    "auroc_px", "f1_px", "ap_px", "aupro",
    "auroc_sp", "f1_sp", "ap_sp",
)

TARGETS = {
    "mvtec_ad": {
        "n_images": 1725,
        "auroc_px": 87.6,
        "f1_px": 43.3,
        "ap_px": 40.8,
        "aupro": 44.0,
        "auroc_sp": 86.1,
        "f1_sp": 90.4,
        "ap_sp": 93.5,
    },
    "visa": {
        "n_images": 2162,
        "auroc_px": 94.2,
        "f1_px": 32.3,
        "ap_px": 25.7,
        "aupro": 86.8,
        "auroc_sp": 78.0,
        "f1_sp": 78.7,
        "ap_sp": 81.4,
    },
}

EXPECTED_CATEGORIES = {
    "mvtec_ad": {
        "bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
        "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
        "transistor", "wood", "zipper",
    },
    "visa": {
        "candle", "capsules", "cashew", "chewinggum", "fryum",
        "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4",
        "pipe_fryum",
    },
}

REQUIRED = (
    ".github/workflows/verify.yml",
    "README.md",
    "README_UPSTREAM.md",
    "SOURCE_PROVENANCE.md",
    "LICENSE",
    "requirements.txt",
    "requirements-upstream.txt",
    "results/summary.csv",
    "results/paper_targets.csv",
    "results/per_category.csv",
    "results/checksums.sha256",
    "results/raw/mvtec_zero_shot.log",
    "results/raw/visa_zero_shot.log",
    "scripts/run_zero_shot.sh",
    "scripts/parse_results.py",
    "data/mvtec.py",
    "data/visa.py",
    "open_clip/model_configs/ViT-L-14-336.json",
    "exps/pretrained/mvtec_pretrained.pth",
    "exps/pretrained/visa_pretrained.pth",
)

errors: list[str] = []


def fail(message: str) -> None:
    errors.append(message)


def keyed_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["dataset"]: row for row in rows}


for relative in REQUIRED:
    if not (ROOT / relative).is_file():
        fail(f"Missing required file: {relative}")

summary_path = ROOT / "results" / "summary.csv"
targets_path = ROOT / "results" / "paper_targets.csv"

if summary_path.is_file() and targets_path.is_file():
    summary = keyed_csv(summary_path)
    paper_targets = keyed_csv(targets_path)

    for dataset, expected in TARGETS.items():
        if dataset not in summary:
            fail(f"Missing summary row for {dataset}")
            continue
        if dataset not in paper_targets:
            fail(f"Missing paper-target row for {dataset}")
            continue

        row = summary[dataset]
        target_row = paper_targets[dataset]
        if int(row["shot"]) != 0:
            fail(f"{dataset}: expected shot=0")
        if int(row["n_images"]) != expected["n_images"]:
            fail(f"{dataset}: unexpected image count")
        if row["status"].upper() != "PASS":
            fail(f"{dataset}: status is not PASS")

        deltas: list[float] = []
        for metric in METRICS:
            reproduced = float(row[metric])
            target = expected[metric]
            recorded_target = float(target_row[metric])
            if abs(recorded_target - target) > 1e-9:
                fail(f"{dataset}: incorrect paper target for {metric}")
            delta = abs(reproduced - target)
            deltas.append(delta)
            if delta > TOLERANCE + 1e-9:
                fail(f"{dataset}: {metric} delta {delta:.1f} exceeds 0.5")

        calculated_max = max(deltas)
        recorded_max = float(row["max_abs_paper_delta"])
        if abs(calculated_max - recorded_max) > 1e-9:
            fail(
                f"{dataset}: recorded maximum delta {recorded_max:.1f} "
                f"does not match calculated {calculated_max:.1f}"
            )
        print(
            f"PASS metrics: {dataset}, {expected['n_images']} images, "
            f"max |delta|={calculated_max:.1f}"
        )

category_path = ROOT / "results" / "per_category.csv"
if category_path.is_file():
    with category_path.open(newline="", encoding="utf-8") as handle:
        category_rows = list(csv.DictReader(handle))
    keys = [(row["dataset"], row["category"]) for row in category_rows]
    if len(keys) != len(set(keys)):
        fail("Duplicate dataset/category rows in per_category.csv")
    for dataset, expected_names in EXPECTED_CATEGORIES.items():
        actual_names = {
            row["category"] for row in category_rows if row["dataset"] == dataset
        }
        if actual_names != expected_names:
            fail(f"{dataset}: per-category names do not match expected set")
    if len(category_rows) == 27:
        print("PASS categories: 15 MVTec-AD + 12 VisA")
    else:
        fail(f"Expected 27 category rows, found {len(category_rows)}")

checksum_path = ROOT / "results" / "checksums.sha256"
covered: set[str] = set()
if checksum_path.is_file():
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            expected_hash, relative = line.split(maxsplit=1)
        except ValueError:
            fail(f"Malformed checksum line: {line}")
            continue
        relative = relative.lstrip("*")
        path = ROOT / relative
        covered.add(relative)
        if not path.is_file():
            fail(f"Checksum target missing: {relative}")
            continue
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            fail(f"Checksum mismatch: {relative}")

    expected_logs = {
        "results/raw/mvtec_zero_shot.log",
        "results/raw/visa_zero_shot.log",
    }
    if not expected_logs.issubset(covered):
        fail("Raw result logs are not fully covered by checksums")
    print(f"PASS checksums: {len(covered)} raw artifacts")

for checkpoint in (
    ROOT / "exps" / "pretrained" / "mvtec_pretrained.pth",
    ROOT / "exps" / "pretrained" / "visa_pretrained.pth",
):
    if checkpoint.is_file() and checkpoint.stat().st_size != 12_597_583:
        fail(f"Unexpected checkpoint size: {checkpoint.relative_to(ROOT)}")

visa_source = ROOT / "data" / "visa.py"
if visa_source.is_file():
    source = visa_source.read_text(encoding="utf-8")
    for expression in ("data.iloc[2]", "data.iloc[3]", "data.iloc[4]"):
        if expression not in source:
            fail(f"Missing pandas compatibility expression: {expression}")

allowed_runtime_symlinks = {"data/mvtec", "data/visa"}
for path in ROOT.rglob("*"):
    if path.is_symlink():
        relative = str(path.relative_to(ROOT))
        if relative not in allowed_runtime_symlinks:
            fail(f"Unexpected symlink: {relative}")

private_markers = (
    "/home/" + "hammad-25",
    "gpu" + "admin",
    "winclip_" + "data",
    "Discrimination-" + "Guarded",
)
text_suffixes = {
    ".py", ".md", ".csv", ".txt", ".sh", ".yml", ".yaml", ".json", ".cff"
}
for path in ROOT.rglob("*"):
    if not path.is_file() or path.is_symlink() or ".git" in path.parts:
        continue
    if path.suffix.lower() not in text_suffixes:
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    for marker in private_markers:
        if marker in text:
            fail(f"Private marker found in {path.relative_to(ROOT)}")

if errors:
    print("\nRepository verification: FAILED", file=sys.stderr)
    for message in errors:
        print(f"- {message}", file=sys.stderr)
    raise SystemExit(1)

print("PASS compatibility, checkpoint, and privacy checks")
print("\nRepository verification: PASSED")
