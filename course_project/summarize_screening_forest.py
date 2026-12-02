"""Validate the matched H3 forest comparison and rebuild its result tables."""

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
KEYS = ["dataset", "seed", "noise_pct", "model"]
DATASETS = ["MagicTelescope", "pol", "house_16H"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(args.runs, float_precision="round_trip")
    expected = pd.MultiIndex.from_product(
        [DATASETS, [3, 4, 5], [0, 50, 100], ["rf", "mlp", "screened_mlp"]], names=KEYS)
    actual = pd.MultiIndex.from_frame(raw[KEYS])
    if not actual.is_unique or len(actual.symmetric_difference(expected)):
        raise ValueError("The matched 81-fit grid is incomplete or has duplicate conditions.")
    if not raw.test_accuracy.between(0, 1).all() or not raw.noise_kind.eq("independent").all():
        raise ValueError("Expected finite accuracies and independent noise.")
    if not raw.groupby(["dataset", "seed"]).test_hash.nunique().eq(1).all():
        raise ValueError("Test fingerprints differ within a dataset and seed.")
    if not raw.groupby(KEYS[:-1]).noise_features.nunique().eq(1).all():
        raise ValueError("Compared models received different injected-column counts.")

    reference = pd.read_csv(ROOT / "results/screening/runs.csv", float_precision="round_trip")
    fields = ["test_hash", "train_rows", "validation_rows", "test_rows", "noise_features",
              "test_accuracy", "retained_original_features", "retained_noise_features"]
    pd.testing.assert_frame_equal(
        reference.set_index(KEYS)[fields].sort_index(),
        raw[raw.model.ne("rf")].set_index(KEYS)[fields].sort_index(),
        atol=1e-14, rtol=1e-14)

    paired = raw.pivot(index=KEYS[:-1], columns="model", values="test_accuracy").reset_index()
    paired = paired.rename(columns={"rf": "random_forest_accuracy", "mlp": "original_mlp_accuracy",
                                    "screened_mlp": "screened_mlp_accuracy"})
    paired["screening_gain_pp"] = 100 * (paired.screened_mlp_accuracy - paired.original_mlp_accuracy)
    paired["original_gap_to_forest_pp"] = 100 * (paired.random_forest_accuracy - paired.original_mlp_accuracy)
    paired["screened_gap_to_forest_pp"] = 100 * (paired.random_forest_accuracy - paired.screened_mlp_accuracy)
    measures = ["original_mlp_accuracy", "screened_mlp_accuracy", "random_forest_accuracy",
                "screening_gain_pp", "original_gap_to_forest_pp", "screened_gap_to_forest_pp"]
    means = paired.groupby("noise_pct")[measures].mean()
    full = paired[paired.noise_pct.eq(100)]
    summary = {
        "fit_count": len(raw),
        "repeated_mlp_fits": 54,
        "additional_forest_fits": 27,
        "full_noise_gap_closed_pct": float(100 * means.loc[100, "screening_gain_pp"]
                                           / means.loc[100, "original_gap_to_forest_pp"]),
        "full_noise_screened_wins_vs_mlp": int(full.screening_gain_pp.gt(0).sum()),
        "full_noise_screened_wins_vs_forest": int(full.screened_gap_to_forest_pp.lt(0).sum()),
        "by_noise": means.to_dict(orient="index"),
        "by_dataset_full_noise": full.groupby("dataset")[measures].mean().to_dict(orient="index"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.output / "paired_accuracy.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
