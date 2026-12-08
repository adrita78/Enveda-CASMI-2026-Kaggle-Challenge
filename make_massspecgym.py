"""Convert MassSpecGym.tsv into the parquet schema the CASMI26 notebook expects.

train.parquet  <- MassSpecGym folds "train" + "val" (the notebook makes its own molecule-level split)
test.parquet   <- fold "test", without structure columns, with a molecule_id per molecule
test_labels.parquet <- molecule_id -> inchikey14 / smiles for the held-out test fold
sample_submission.csv <- placeholder (the notebook reads it but never uses it)

usage: python make_massspecgym.py <MassSpecGym.tsv> <out_dir>
"""
import os
import sys

import numpy as np
import pandas as pd


def parse_floats(s):
    return np.array([float(x) for x in str(s).split(",") if x], dtype=np.float64)


def main(tsv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(tsv, sep="\t")
    print("rows:", len(df), "folds:", df["fold"].value_counts().to_dict())

    mzs = df["mzs"].map(parse_floats)
    ints = df["intensities"].map(parse_floats)
    ints = ints.map(lambda a: a / a.max() if len(a) and a.max() > 0 else a)

    ce = pd.to_numeric(df["collision_energy"], errors="coerce")

    out = pd.DataFrame({
        "spectrum_id": df["identifier"],
        "inchikey14": df["inchikey"].str[:14],
        "normalized_smiles": df["smiles"],
        "molecular_formula": df["formula"],
        "precursor_mz": df["precursor_mz"].astype(float),
        "adduct": df["adduct"],
        "ionization_mode": "positive",  # MassSpecGym is positive mode only
        "instrument_type": df["instrument_type"],
        "collision_energy_ev": [None if np.isnan(v) else float(v) for v in ce],
        "ms2_mzs": list(mzs),
        "ms2_normalized_intensities": list(ints),
        "num_peaks": mzs.map(len).astype(int),
        "ingest_lib": "MassSpecGym",
        "fold": df["fold"],
    })

    train = out[out["fold"].isin(["train", "val"])].drop(columns="fold").reset_index(drop=True)
    test_full = out[out["fold"] == "test"].drop(columns="fold").reset_index(drop=True)

    keys = sorted(test_full["inchikey14"].unique())
    mol_id = {k: f"MSG_TEST_{i:05d}" for i, k in enumerate(keys)}
    test_full["molecule_id"] = test_full["inchikey14"].map(mol_id)

    labels = (test_full[["molecule_id", "inchikey14", "normalized_smiles"]]
              .drop_duplicates("molecule_id").reset_index(drop=True))
    test = test_full.drop(columns=["inchikey14", "normalized_smiles", "molecular_formula"])

    train.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    test.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    labels.to_parquet(os.path.join(out_dir, "test_labels.parquet"), index=False)
    pd.DataFrame({"molecule_id": labels["molecule_id"], "smiles_1": ""}).to_csv(
        os.path.join(out_dir, "sample_submission.csv"), index=False)

    print("train spectra:", len(train), "molecules:", train["inchikey14"].nunique())
    print("test spectra:", len(test), "molecules:", test["molecule_id"].nunique())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
