import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from preprocess import molecular_descriptors


def scaffold_of(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_split(smiles_list, seed=42, train_ratio=0.8, valid_ratio=0.1):
    rng = np.random.default_rng(seed)
    scaffold_to_indices = {}
    for index, smiles in enumerate(smiles_list):
        scaffold_to_indices.setdefault(scaffold_of(smiles), []).append(index)

    groups = list(scaffold_to_indices.values())
    rng.shuffle(groups)
    n = len(smiles_list)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))
    train_idx, valid_idx, test_idx = [], [], []
    counts = [0, 0, 0]
    for group in groups:
        if counts[0] + len(group) <= train_end:
            train_idx.extend(group)
            counts[0] += len(group)
        elif counts[0] + counts[1] + len(group) <= valid_end:
            valid_idx.extend(group)
            counts[1] += len(group)
        else:
            test_idx.extend(group)
            counts[2] += len(group)
    return np.array(train_idx), np.array(valid_idx), np.array(test_idx)


def fingerprint_features(smiles_list, radius=2, nbits=2048):
    matrix = np.zeros((len(smiles_list), nbits), dtype=np.float32)
    descriptors = np.zeros((len(smiles_list), 9), dtype=np.float32)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES in modeling pipeline: {smiles}")
        fp = generator.GetFingerprint(mol)
        matrix[i] = np.asarray(fp)
        descriptors[i] = molecular_descriptors(mol)
    return matrix, descriptors


def metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train(processed_csv: Path, output_dir: Path):
    df = pd.read_csv(processed_csv)
    smiles = df["smiles"].tolist()
    y = df["exp"].to_numpy(dtype=np.float32)
    train_idx, valid_idx, test_idx = scaffold_split(smiles)

    fp_all, desc_all = fingerprint_features(smiles, nbits=2048)
    fp_baseline, _ = fingerprint_features(smiles, nbits=1024)
    X_baseline = fp_baseline
    X_improved = np.concatenate([fp_all, desc_all], axis=1)

    baseline = make_pipeline(
        StandardScaler(with_mean=False),
        Ridge(alpha=10.0),
    )
    baseline.fit(X_baseline[train_idx], y[train_idx])

    improved = ExtraTreesRegressor(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )
    improved.fit(X_improved[train_idx], y[train_idx])

    split_results = {}
    for name, model, X in [
        ("baseline_ridge", baseline, X_baseline),
        ("improved_extra_trees", improved, X_improved),
    ]:
        split_results[name] = {}
        for split_name, idx in [
            ("validation", valid_idx),
            ("test", test_idx),
        ]:
            split_results[name][split_name] = metrics(y[idx], model.predict(X[idx]))

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, output_dir / "baseline_ridge.joblib")
    joblib.dump(improved, output_dir / "model.joblib")
    np.save(output_dir / "test_indices.npy", test_idx)
    np.save(output_dir / "valid_indices.npy", valid_idx)
    np.save(output_dir / "train_indices.npy", train_idx)

    report = {
        "seed": 42,
        "split": "Murcko scaffold",
        "split_sizes": {
            "train": len(train_idx),
            "validation": len(valid_idx),
            "test": len(test_idx),
        },
        "baseline": "1024-bit Morgan ECFP + Ridge",
        "improved": "2048-bit Morgan ECFP + 9 RDKit descriptors + Extra Trees",
        "results": split_results,
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="processed.csv")
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()
    train(Path(args.input), Path(args.output_dir))
