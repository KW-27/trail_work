import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from preprocess import molecular_descriptors
from train import metrics


def evaluate(test_csv: Path, model_dir: Path, output_dir: Path):
    df = pd.read_csv(test_csv)
    if not {"smiles", "exp"}.issubset(df.columns):
        raise ValueError("test.csv must contain 'smiles' and 'exp' columns")

    model = joblib.load(model_dir / "model.joblib")
    predictions = []
    valid_mask = []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    valid_indices = []
    feature_rows = []
    for smiles in df["smiles"]:
        if pd.isna(smiles) or len(str(smiles)) > 1000:
            predictions.append(np.nan)
            valid_mask.append(False)
            continue
        mol = Chem.MolFromSmiles(str(smiles)) if pd.notna(smiles) else None
        if mol is None:
            predictions.append(np.nan)
            valid_mask.append(False)
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        mol = Chem.MolFromSmiles(canonical)
        fp = generator.GetFingerprint(mol)
        X = np.concatenate([
            np.asarray(fp, dtype=np.float32),
            molecular_descriptors(mol),
        ])
        valid_indices.append(len(predictions))
        feature_rows.append(X)
        valid_mask.append(True)
        predictions.append(np.nan)

    if feature_rows:
        X_test = np.vstack(feature_rows)
        predicted_values = model.predict(X_test)
        for row_index, prediction in zip(valid_indices, predicted_values):
            predictions[row_index] = float(prediction)

    df["prediction"] = predictions
    df["valid_smiles"] = valid_mask
    df["exp"] = pd.to_numeric(df["exp"], errors="coerce")
    labeled = (
        df["valid_smiles"]
        & df["exp"].notna()
        & df["exp"].between(-10.0, 10.0)
    )
    report = {
        "input_rows": len(df),
        "valid_smiles": int(df["valid_smiles"].sum()),
        "invalid_or_missing_smiles": int((~df["valid_smiles"]).sum()),
        "labeled_and_valid": int(labeled.sum()),
        "predictions_file": "predictions.csv",
    }
    if labeled.any():
        report["metrics"] = metrics(df.loc[labeled, "exp"], df.loc[labeled, "prediction"])

    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", required=True)
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    evaluate(Path(args.test), Path(args.model_dir), Path(args.output_dir))
