import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


EXPECTED_COLUMNS = ["CMPD_CHEMBLID", "exp", "smiles"]


def canonicalize_smiles(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None
    if len(smiles) > 1000:
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, canonical=True), mol


def molecular_descriptors(mol):
    names = [
        "MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
        "NumRotatableBonds", "RingCount", "FractionCSP3", "HeavyAtomCount",
    ]
    functions = [
        Descriptors.MolWt, Descriptors.MolLogP, Descriptors.NumHDonors,
        Descriptors.NumHAcceptors, Descriptors.TPSA,
        Descriptors.NumRotatableBonds, Descriptors.RingCount,
        Descriptors.FractionCSP3, Descriptors.HeavyAtomCount,
    ]
    return np.array([fn(mol) for fn in functions], dtype=np.float32)


def preprocess(input_csv: Path, output_csv: Path):
    df = pd.read_csv(input_csv)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["exp"] = pd.to_numeric(df["exp"], errors="coerce")
    rows = []
    invalid_count = 0
    duplicate_smiles = 0
    conflicting_labels = 0

    for row in df.itertuples(index=False):
        canonical, mol = canonicalize_smiles(getattr(row, "smiles"))
        label = getattr(row, "exp")
        if canonical is None or not np.isfinite(label) or not (-10.0 <= float(label) <= 10.0):
            invalid_count += 1
            continue
        rows.append({
            "CMPD_CHEMBLID": getattr(row, "CMPD_CHEMBLID"),
            "exp": float(label),
            "smiles": canonical,
        })

    clean = pd.DataFrame(rows)
    before_duplicate = len(clean)
    clean = clean.sort_values("CMPD_CHEMBLID")
    groups = clean.groupby("smiles", sort=False)
    deduplicated = []
    for smiles, group in groups:
        if len(group) > 1:
            duplicate_smiles += len(group) - 1
            values = group["exp"].to_numpy()
            if np.nanstd(values) > 1e-8:
                conflicting_labels += 1
        deduplicated.append({
            "CMPD_CHEMBLID": group["CMPD_CHEMBLID"].iloc[0],
            "exp": float(group["exp"].mean()),
            "smiles": smiles,
        })
    clean = pd.DataFrame(deduplicated)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(output_csv, index=False)
    print({
        "input_rows": len(df),
        "invalid_or_missing_rows": invalid_count,
        "rows_before_smiles_deduplication": before_duplicate,
        "duplicate_smiles_removed": duplicate_smiles,
        "smiles_with_conflicting_labels": conflicting_labels,
        "final_rows": len(clean),
    })
    return clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="Lipophilicity.csv")
    parser.add_argument("--output", default="processed.csv")
    args = parser.parse_args()
    preprocess(Path(args.input), Path(args.output))
