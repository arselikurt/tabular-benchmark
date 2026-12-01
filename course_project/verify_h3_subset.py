"""Validate Furkan's independent 12-fit H3 subset and compare its reference rows."""

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean


MODELS = ("mlp", "screened_mlp")
SEEDS = (3, 4, 5)
NOISE_LEVELS = (0, 100)
FEATURE_COUNTS = {"pol": 26, "house_16H": 16}
TASK_IDS = {"pol": 361062, "house_16H": 361063}


def read_grid(path, dataset, *, reference=False):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if reference:
        rows = [row for row in rows if row["dataset"] == dataset
                and int(row["seed"]) in SEEDS
                and int(row["noise_pct"]) in NOISE_LEVELS
                and row["model"] in MODELS]
    expected = set(itertools.product(SEEDS, NOISE_LEVELS, MODELS))
    grid = {}
    for row in rows:
        key = (int(row["seed"]), int(row["noise_pct"]), row["model"])
        if row["dataset"] != dataset or key not in expected or key in grid:
            raise ValueError(f"Unexpected or duplicate condition in {path}: {row}")
        # The original independent-noise CSV predates the noise_kind column.
        if row.get("noise_kind", "independent") != "independent":
            raise ValueError("The H3 reference comparison requires independent noise.")
        if int(row["task_id"]) != TASK_IDS[dataset]:
            raise ValueError("Unexpected OpenML task ID.")
        if not row["test_hash"] or len(row["test_hash"]) != 16:
            raise ValueError("A 16-character test fingerprint is required.")
        for field in ("train_accuracy", "validation_accuracy", "test_accuracy"):
            value = float(row[field])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {field} for {key}.")
        if not 1 <= int(row["epochs"]) <= 300:
            raise ValueError("Each MLP must have between 1 and 300 recorded epochs.")
        for field in ("train_rows", "validation_rows", "test_rows"):
            if int(row[field]) <= 0:
                raise ValueError(f"Invalid {field}.")
        feature_count = FEATURE_COUNTS[dataset]
        noise_count = feature_count * key[1] // 100
        if int(row["noise_features"]) != noise_count:
            raise ValueError(f"Unexpected injected-column count for {key}.")
        if not 0 <= int(row["retained_original_features"]) <= feature_count:
            raise ValueError("Invalid retained-original-column count.")
        if not 0 <= int(row["retained_noise_features"]) <= noise_count:
            raise ValueError("Invalid retained-noise-column count.")
        grid[key] = row
    if set(grid) != expected:
        raise ValueError(f"Expected exactly 12 fits. Missing conditions: {sorted(expected - set(grid))}")
    for seed in SEEDS:
        matched = [row for key, row in grid.items() if key[0] == seed]
        for field in ("test_hash", "train_rows", "validation_rows", "test_rows"):
            if len({row[field] for row in matched}) != 1:
                raise ValueError(f"The four rows for seed {seed} disagree on {field}.")
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=FEATURE_COUNTS, default="pol")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    actual = read_grid(args.runs, args.dataset)
    reference = read_grid(args.reference, args.dataset, reference=True)
    comparison = []
    for key in sorted(actual):
        row, baseline = actual[key], reference[key]
        for field in ("test_hash", "train_rows", "validation_rows", "test_rows"):
            if row[field] != baseline[field]:
                raise ValueError(f"Reference mismatch in {field} for {key}.")
        accuracy_delta = 100 * (float(row["test_accuracy"]) - float(baseline["test_accuracy"]))
        comparison.append({
            "dataset": args.dataset, "seed": key[0], "noise_pct": key[1], "model": key[2],
            "test_hash": row["test_hash"],
            "reference_accuracy_pct": 100 * float(baseline["test_accuracy"]),
            "rerun_accuracy_pct": 100 * float(row["test_accuracy"]),
            "rerun_minus_reference_pp": accuracy_delta,
            "retained_original_features": int(row["retained_original_features"]),
            "retained_noise_features": int(row["retained_noise_features"]),
            "reference_retained_original_features": int(baseline["retained_original_features"]),
            "reference_retained_noise_features": int(baseline["retained_noise_features"]),
        })
    paired = []
    for seed, noise in itertools.product(SEEDS, NOISE_LEVELS):
        original = actual[(seed, noise, "mlp")]
        screened = actual[(seed, noise, "screened_mlp")]
        paired.append({
            "seed": seed, "noise_pct": noise, "test_hash": original["test_hash"],
            "mlp_pct": 100 * float(original["test_accuracy"]),
            "screened_mlp_pct": 100 * float(screened["test_accuracy"]),
            "gain_pp": 100 * (float(screened["test_accuracy"]) - float(original["test_accuracy"])),
            "retained_noise_features": int(screened["retained_noise_features"]),
        })
    means = {str(noise): {
        "mlp_pct": mean(pair["mlp_pct"] for pair in paired if pair["noise_pct"] == noise),
        "screened_mlp_pct": mean(pair["screened_mlp_pct"] for pair in paired if pair["noise_pct"] == noise),
        "gain_pp": mean(pair["gain_pp"] for pair in paired if pair["noise_pct"] == noise),
    } for noise in NOISE_LEVELS}
    full_noise = [pair for pair in paired if pair["noise_pct"] == 100]
    summary = {
        "dataset": args.dataset,
        "run_file": str(args.runs), "reference_file": str(args.reference),
        "fit_count": len(actual), "all_reference_hashes_match": True,
        "accuracy_rows_equal_within_1e_minus_10_pp": sum(
            abs(row["rerun_minus_reference_pp"]) <= 1e-10 for row in comparison),
        "max_absolute_accuracy_difference_pp": max(
            abs(row["rerun_minus_reference_pp"]) for row in comparison),
        "retention_rows_matching_reference": sum(
            row["retained_original_features"] == row["reference_retained_original_features"]
            and row["retained_noise_features"] == row["reference_retained_noise_features"]
            for row in comparison),
        "by_noise": means,
        "full_noise_improved_pairs": sum(pair["gain_pp"] > 0 for pair in full_noise),
        "full_noise_removed_injected_columns": 3 * FEATURE_COUNTS[args.dataset]
            - sum(pair["retained_noise_features"] for pair in full_noise),
        "full_noise_injected_columns": 3 * FEATURE_COUNTS[args.dataset],
        "scope": "Independent dataset check. The declared H3 decision uses all three datasets.",
        "paired_results": paired,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
