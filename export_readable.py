import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DESCRIPTOR_NAMES = [
    "MolWt",
    "MolLogP",
    "NumHDonors",
    "NumHAcceptors",
    "TPSA",
    "NumRotatableBonds",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
]


def export_model_summaries(model_dir: Path):
    baseline = joblib.load(model_dir / "baseline_ridge.joblib")
    ridge = baseline.named_steps["ridge"]
    coefficients = np.asarray(ridge.coef_).reshape(-1)
    coefficient_table = pd.DataFrame({
        "feature": [f"morgan_bit_{i:04d}" for i in range(len(coefficients))],
        "coefficient": coefficients,
    })
    coefficient_table["abs_coefficient"] = coefficient_table["coefficient"].abs()
    coefficient_table.sort_values("abs_coefficient", ascending=False).to_csv(
        model_dir / "baseline_ridge_coefficients.csv", index=False
    )
    (model_dir / "baseline_ridge_summary.txt").write_text(
        "\n".join([
            "Baseline model: Morgan fingerprint + Ridge regression",
            f"Input features: {len(coefficients)} Morgan fingerprint bits",
            f"Ridge alpha: {ridge.alpha}",
            f"Intercept: {float(np.asarray(ridge.intercept_).reshape(-1)[0]):.8f}",
            "Coefficients are sorted by absolute magnitude in "
            "baseline_ridge_coefficients.csv.",
            "Coefficients are model parameters, not standalone causal effects.",
        ]) + "\n",
        encoding="utf-8",
    )

    model = joblib.load(model_dir / "model.joblib")
    feature_names = (
        [f"morgan_bit_{i:04d}" for i in range(2048)] + DESCRIPTOR_NAMES
    )
    importances = np.asarray(model.feature_importances_).reshape(-1)
    if len(importances) != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} model features, got {len(importances)}"
        )
    importance_table = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)
    importance_table.to_csv(model_dir / "model_feature_importances.csv", index=False)
    (model_dir / "model_summary.txt").write_text(
        "\n".join([
            "Improved model: Morgan fingerprints + RDKit descriptors + Extra Trees",
            f"Estimator: {type(model).__name__}",
            f"Number of trees: {model.n_estimators}",
            f"Number of input features: {len(feature_names)}",
            f"max_features: {model.max_features}",
            f"min_samples_leaf: {model.min_samples_leaf}",
            f"random_state: {model.random_state}",
            "All feature importances are listed in model_feature_importances.csv.",
            "Tree feature importance is a model statistic, not a causal explanation.",
        ]) + "\n",
        encoding="utf-8",
    )


def export_split_indices(model_dir: Path, processed_csv: Path):
    df = pd.read_csv(processed_csv)
    pieces = []
    for split_name in ("train", "valid", "test"):
        indices = np.load(model_dir / f"{split_name}_indices.npy")
        pd.Series(indices, name="processed_row_index").to_csv(
            model_dir / f"{split_name}_indices.txt",
            index=False,
            header=False,
        )
        piece = df.iloc[indices][["CMPD_CHEMBLID", "exp", "smiles"]].copy()
        piece.insert(0, "processed_row_index", indices)
        piece.insert(0, "split", split_name)
        pieces.append(piece)
    pd.concat(pieces, ignore_index=True).to_csv(
        model_dir / "split_membership.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(
        description="Export readable text summaries of saved models and split arrays."
    )
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--processed", default="processed.csv")
    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    export_model_summaries(model_dir)
    export_split_indices(model_dir, Path(args.processed))
    print(f"Readable exports written to: {model_dir.resolve()}")


if __name__ == "__main__":
    main()
