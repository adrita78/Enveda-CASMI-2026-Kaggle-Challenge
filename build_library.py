"""Turn a table of SMILES into a candidate-library file for make_submission.py.

For every molecule: largest fragment of the SMILES, RDKit InChIKey14, RDKit exact mass and
the notebook's fingerprint (Morgan radius 2, 2048 bits), computed exactly as for the training
molecules so the two libraries are comparable. Output: a .npz with
  smiles (object), ik (object, InChIKey14), mass (float64), fp (uint8, packed bits [N, 256])

usage: python -I build_library.py <input.csv|.tsv> <smiles_column> <out.npz> [--name NAME]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_gen = None


def _one(smi):
    global _gen
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    if _gen is None:
        _gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if not isinstance(smi, str) or not smi:
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
    except Exception:
        return None
    if mol is None:
        return None
    if "." in smi:  # salts / multi-component entries: keep the largest fragment
        frags = Chem.GetMolFrags(mol, asMols=True)
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    ik = Chem.MolToInchiKey(mol)
    if not ik:
        return None
    arr = np.zeros((2048,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_gen.GetFingerprint(mol), arr)
    return Chem.MolToSmiles(mol), ik[:14], Descriptors.ExactMolWt(mol), np.packbits(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("smiles_column")
    ap.add_argument("out")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    t = time.time()
    sep = "\t" if a.path.endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(a.path, sep=sep, usecols=[a.smiles_column], dtype=str)
    smiles = df[a.smiles_column].tolist()
    print(f"{a.name or a.path}: {len(smiles)} rows read in {time.time() - t:.0f}s", flush=True)

    t = time.time()
    with Pool(max(1, min(18, os.cpu_count() - 2))) as p:
        res = p.map(_one, smiles, chunksize=2000)
    ok = [r for r in res if r is not None]
    print(f"parsed {len(ok)}/{len(smiles)} in {time.time() - t:.0f}s", flush=True)

    out_smiles = np.array([r[0] for r in ok], dtype=object)
    ik = np.array([r[1] for r in ok], dtype=object)
    mass = np.array([r[2] for r in ok], dtype=np.float64)
    fp = np.stack([r[3] for r in ok])
    # one entry per InChIKey14 (first occurrence wins)
    _, first = np.unique(ik, return_index=True)
    first.sort()
    print(f"unique InChIKey14: {len(first)}", flush=True)
    np.savez(a.out, smiles=out_smiles[first], ik=ik[first], mass=mass[first], fp=fp[first])
    print("saved:", a.out, f"({os.path.getsize(a.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    sys.exit(main())
