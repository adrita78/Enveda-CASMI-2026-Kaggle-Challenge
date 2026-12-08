"""Write a small fake dataset in the CASMI26 notebook's schema, for a smoke test only.

Molecules are valid RDKit structures built from fragment combinations; spectra are random
peaks below the precursor m/z. Nothing here is chemically meaningful.

usage: python make_synthetic.py <out_dir> [n_molecules] [spectra_per_molecule]
"""
import os
import random
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

FRAGMENTS = ["C", "CC", "CCC", "C(C)C", "O", "N", "C(=O)O", "C(=O)N", "c1ccccc1",
             "c1ccncc1", "C1CCCCC1", "Cl", "F", "S", "C=C", "OC", "C#N", "c1ccoc1"]
ADDUCTS = ["[M+H]+", "[M+Na]+", "[M-H]-", "[M+NH4]+"]
INSTRUMENTS = ["Orbitrap", "QTOF", "timsTOF"]
LIBS = ["SYN_A", "SYN_B"]


def make_molecules(n, rng):
    seen = {}
    while len(seen) < n:
        smi = "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(2, 6)))
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        key = Chem.MolToInchiKey(mol)[:14]
        if key and key not in seen:
            seen[key] = mol
    return seen


def main(out_dir, n_mol=400, per_mol=6):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    mols = make_molecules(n_mol, rng)

    rows = []
    for key, mol in mols.items():
        mass = Descriptors.ExactMolWt(mol)
        for _ in range(per_mol):
            adduct = rng.choice(ADDUCTS)
            prec = mass + (1.007 if adduct.endswith("+") else -1.007)
            k = int(nrng.integers(3, 80))
            mzs = np.sort(nrng.uniform(30, max(prec, 31), size=k))
            ints = nrng.random(k)
            rows.append({
                "inchikey14": key,
                "normalized_smiles": Chem.MolToSmiles(mol),
                "molecular_formula": rdMolDescriptors.CalcMolFormula(mol),
                "precursor_mz": float(prec),
                "adduct": adduct,
                "ionization_mode": "positive" if adduct.endswith("+") else "negative",
                "instrument_type": rng.choice(INSTRUMENTS),
                "collision_energy_ev": (None if rng.random() < 0.2
                                        else float(rng.choice([10, 20, 30, 40]))),
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": ints / ints.max(),
                "num_peaks": k,
                "ingest_lib": rng.choice(LIBS),
            })
    df = pd.DataFrame(rows)

    test_keys = set(rng.sample(sorted(df["inchikey14"].unique()), max(1, n_mol // 10)))
    train = df[~df["inchikey14"].isin(test_keys)].reset_index(drop=True)
    test = df[df["inchikey14"].isin(test_keys)].reset_index(drop=True)
    test["molecule_id"] = test["inchikey14"].map(
        {k: f"SYN_TEST_{i:04d}" for i, k in enumerate(sorted(test_keys))})
    test = test.drop(columns=["inchikey14", "normalized_smiles", "molecular_formula"])

    train.to_parquet(os.path.join(out_dir, "train.parquet"), index=False)
    test.to_parquet(os.path.join(out_dir, "test.parquet"), index=False)
    pd.DataFrame({"molecule_id": sorted(test["molecule_id"].unique()), "smiles_1": ""}).to_csv(
        os.path.join(out_dir, "sample_submission.csv"), index=False)
    print("train spectra:", len(train), "molecules:", train["inchikey14"].nunique())
    print("test spectra:", len(test), "molecules:", test["molecule_id"].nunique())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], *(int(x) for x in a[1:]))
