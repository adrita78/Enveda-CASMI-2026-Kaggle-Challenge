"""Build a CASMI26 submission from the 10-epoch ablation checkpoints.

Pipeline (per molecule):
  1. predicted fingerprint = mean of sigmoid outputs over all the molecule's spectra
  2. neutral mass = median over spectra of (precursor_mz - adduct shift)
  3. candidates = training-set molecules (unique InChIKey14, 275,810) whose exact mass is
     within 10 ppm; if fewer than 25, wider windows (20, 50, 100, 500 ppm, 0.5 Da, ...)
     fill the remaining slots, always ranked below the tighter window
  4. rank candidates by cosine(predicted probabilities, candidate Morgan fingerprint)
  5. top 25 SMILES joined by ";" (sample_submission.csv format)

Model choice: every checkpoint, plus the mean of all eight, is scored with MRR@25 on the
notebook's held-out validation molecules (spectra with the 7 adducts that occur in test),
using the same candidate library. The best option on validation writes the submission.
The validation molecules are in the library, so validation measures ranking when the
answer is among the candidates; test molecules may not be in the training library at all.

env: DATA_DIR (competition files), OUT_DIR (output folder),
     CKPT_DIR (folder searched recursively for *_best.pt), NUM_WORKERS (default 8)
     EXTRA_LIBRARY  comma-separated .npz files from build_library.py, merged with the training
                    molecules (training wins on duplicate InChIKey14); CHOOSE=<option> fixes the model
"""
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_notebook  # noqa: E402

OUT_DIR = run_notebook.OUT_DIR
CKPT_DIR = os.path.abspath(os.environ["CKPT_DIR"])
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "8"))
TOP_K = 25

# m/z shift for singly charged ions: precursor_mz = M + shift (electron mass included)
ADDUCT_SHIFT = {
    "[M+H]+": 1.007276,
    "[M-H]-": -1.007276,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,  # formate adduct
}
WINDOWS_PPM = [10, 20, 50, 100, 500]
WINDOWS_DA = [0.5, 2.0, 10.0, 1e9]


def _exact_mass(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    return Descriptors.ExactMolWt(m) if m is not None else np.nan


def neutral_mass(df):
    shift = df["adduct"].map(ADDUCT_SHIFT)
    return (df["precursor_mz"] - shift).to_numpy()


class Library:
    def __init__(self, keys, smiles, masses, fp_matrix, device):
        ok = np.isfinite(masses)
        self.keys = np.asarray(keys)[ok]
        self.smiles = np.asarray(smiles)[ok]
        order = np.argsort(masses[ok])
        self.keys, self.smiles = self.keys[order], self.smiles[order]
        self.mass = masses[ok][order]
        fp = torch.as_tensor(fp_matrix[ok][order], dtype=torch.float32)
        fp = fp / fp.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.fp = fp.to(device=device, dtype=torch.float16)

    def window(self, m, tol):
        return np.searchsorted(self.mass, m - tol, "left"), np.searchsorted(self.mass, m + tol, "right")

    def tiers(self, m):
        """Candidate index tiers, tightest first, until at least TOP_K candidates in total."""
        tols = [m * p * 1e-6 for p in WINDOWS_PPM] + WINDOWS_DA
        out, prev = [], None
        for tol in tols:
            lo, hi = self.window(m, tol)
            # windows are nested: the new tier is what this window adds around the previous one
            new = np.arange(lo, hi) if prev is None else np.r_[np.arange(lo, prev[0]),
                                                               np.arange(prev[1], hi)]
            if len(new):
                out.append(new)
            prev = (lo, hi)
            if hi - lo >= TOP_K:
                break
        return out

    def rank(self, m, preds):
        """preds: [n_options, 2048] tensor (unit norm). Returns per option the top-K library rows."""
        result = [[] for _ in range(preds.shape[0])]
        for tier in self.tiers(m):
            sc = (self.fp[torch.as_tensor(tier, device=preds.device)] @ preds.T).float().cpu().numpy()
            for o in range(preds.shape[0]):
                need = TOP_K - len(result[o])
                if need > 0:
                    result[o].extend(tier[np.argsort(-sc[:, o], kind="stable")[:need]])
        return result


def predict(g, model_paths, df, categories, rows, device):
    """Sigmoid outputs of each model for df rows -> dict name -> [len(rows), 2048] float32."""
    ds = g["SpectrumDataset"](df=df, row_indices=rows, categories=categories, fp_indices=None)
    loader = torch.utils.data.DataLoader(ds, batch_size=2048, shuffle=False, num_workers=NUM_WORKERS)
    batches = [tuple(t for t in b[:4]) for b in loader]
    out = {}
    for name, path in model_paths.items():
        model = g["SpectrumFingerprintAblation"](
            category_sizes=g["category_sizes"], hidden_dim=1024, embedding_dim=8, dropout=0.2,
            **g["ablation_configs"][name.split("@")[0]]).to(device)  # "@tag" distinguishes checkpoints of one config
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        with torch.no_grad():
            out[name] = np.concatenate([
                torch.sigmoid(model(*(t.to(device) for t in b))).float().cpu().numpy()
                for b in batches])
        del model
    out[f"ensemble_all{len(model_paths)}"] = np.mean([out[n] for n in model_paths], axis=0)
    return out


def molecule_rankings(lib, preds, group_index, n_groups, masses, device):
    """Average spectra per group, rank. Returns option -> list of top-K row lists per group."""
    names = list(preds)
    counts = np.bincount(group_index, minlength=n_groups)[:, None]
    mol_pred = {}
    for n in names:
        s = np.zeros((n_groups, preds[n].shape[1]), dtype=np.float64)
        np.add.at(s, group_index, preds[n])
        mol_pred[n] = s / counts
    ranked = {n: [] for n in names}
    for i in range(n_groups):
        P = torch.as_tensor(np.stack([mol_pred[n][i] for n in names]), dtype=torch.float32,
                            device=device)
        P = (P / P.norm(dim=1, keepdim=True).clamp_min(1e-8)).to(torch.float16)
        for n, top in zip(names, lib.rank(masses[i], P)):
            ranked[n].append(top)
    return ranked


def main():
    t0 = time.time()
    g = run_notebook.main(stop_before=37)  # notebook setup (data, fingerprints, split, vocabularies)
    device = g["DEVICE"]
    train_df, test_df = g["train_df"], g["test_df"]
    mt, fp_matrix = g["molecule_table"], g["fp_matrix"]

    model_paths = {}
    for p in sorted(glob.glob(os.path.join(CKPT_DIR, "**", "*_best.pt"), recursive=True)):
        model_paths[os.path.basename(p)[:-len("_best.pt")]] = p
    print("checkpoints:", list(model_paths), flush=True)

    with Pool(16) as pool:
        masses = np.array(pool.map(_exact_mass, mt["normalized_smiles"].tolist(), chunksize=2000))
    keys = mt["inchikey14"].to_numpy().astype(object)
    smiles = mt["normalized_smiles"].to_numpy().astype(object)
    fps = fp_matrix
    source = np.array(["train"] * len(keys), dtype=object)
    for path in [x for x in os.environ.get("EXTRA_LIBRARY", "").split(",") if x.strip()]:
        z = np.load(path.strip(), allow_pickle=True)
        name = os.path.splitext(os.path.basename(path.strip()))[0]
        # pandas isin is hash-based; np.isin on object arrays degrades to an O(n*m) loop (hours here)
        new = ~pd.Index(z["ik"]).isin(keys)  # training molecules win; add only new InChIKey14s
        overlap = (~new).sum()
        print(f"extra library {name}: {len(z['ik'])} molecules, {overlap} already in training "
              f"({overlap / len(z['ik']):.1%}); training molecules found in it: "
              f"{pd.Index(keys).isin(z['ik']).mean():.1%}", flush=True)
        keys = np.concatenate([keys, z["ik"][new]])
        smiles = np.concatenate([smiles, z["smiles"][new]])
        masses = np.concatenate([masses, z["mass"][new]])
        fps = np.concatenate([fps, np.unpackbits(z["fp"][new], axis=1)])
        source = np.concatenate([source, np.array([name] * int(new.sum()), dtype=object)])
    lib = Library(keys, smiles, masses, fps, device)
    print(f"library: {len(lib.keys)} molecules with exact mass "
          f"({dict(zip(*np.unique(source, return_counts=True)))})", flush=True)

    # ---------------- validation (model choice) ----------------
    val_keys = set(mt.iloc[g["mol_val_idx"]]["inchikey14"])
    vmask = (train_df["inchikey14"].isin(val_keys) & train_df["adduct"].isin(ADDUCT_SHIFT)).to_numpy()
    vrows = np.flatnonzero(vmask)
    vdf = train_df.iloc[vrows]
    vkeys, vgroup = np.unique(vdf["inchikey14"].to_numpy(), return_inverse=True)
    vmass = pd.Series(neutral_mass(vdf)).groupby(vgroup).median().to_numpy()
    print(f"validation: {len(vrows)} spectra, {len(vkeys)} molecules", flush=True)

    vpred = predict(g, model_paths, train_df, g["train_categories"], vrows, device)
    vranked = molecule_rankings(lib, vpred, vgroup, len(vkeys), vmass, device)
    rows = []
    true_mass = pd.Series(lib.mass, index=lib.keys)
    tm = true_mass.reindex(vkeys).to_numpy()
    within10 = np.abs(tm - vmass) <= vmass * 10e-6
    for n, tops in vranked.items():
        rr = []
        for k, top in zip(vkeys, tops):
            hits = np.flatnonzero(lib.keys[top] == k)
            rr.append(1.0 / (hits[0] + 1) if len(hits) else 0.0)
        rr = np.array(rr)
        rows.append({"option": n, "MRR@25": rr.mean(), "hit@1": (rr == 1).mean(),
                     "hit@25": (rr > 0).mean(), "MRR@25_if_mass_within_10ppm": rr[within10].mean()})
    vres = pd.DataFrame(rows).sort_values("MRR@25", ascending=False).reset_index(drop=True)
    vres.to_csv(os.path.join(OUT_DIR, "validation_retrieval.csv"), index=False)
    vcnt = np.array([hi - lo for lo, hi in (lib.window(m, m * 10e-6) for m in vmass)])
    print(f"\nvalidation candidates within 10 ppm: median {np.median(vcnt):.0f}, mean {vcnt.mean():.0f}")
    print(f"true molecule within 10 ppm of the computed neutral mass: {within10.mean():.1%}")
    print(vres.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    best = os.environ.get("CHOOSE") or vres.iloc[0]["option"]  # CHOOSE=<option> overrides the validation pick
    assert best in set(vres["option"]), f"CHOOSE={best!r} is not one of {list(vres['option'])}"
    print("chosen:", best, "(forced by CHOOSE)" if os.environ.get("CHOOSE") else "(best on validation)", flush=True)

    # ---------------- test (submission) ----------------
    trows = np.arange(len(test_df))
    tpred = predict(g, model_paths, test_df, g["test_categories"], trows, device)
    tpred = {best: tpred[best]}
    tkeys, tgroup = np.unique(test_df["molecule_id"].to_numpy(), return_inverse=True)
    tmass = pd.Series(neutral_mass(test_df)).groupby(tgroup).median().to_numpy()
    tranked = molecule_rankings(lib, tpred, tgroup, len(tkeys), tmass, device)[best]
    n10 = [lib.window(m, m * 10e-6) for m in tmass]
    sub = pd.DataFrame({"molecule_id": tkeys,
                        "smiles": [";".join(lib.smiles[top]) for top in tranked]})

    sample = pd.read_csv(os.path.join(run_notebook.DATA_DIR, "sample_submission.csv"))
    sub = sample[["molecule_id"]].merge(sub, on="molecule_id", how="left")
    assert sub["smiles"].notna().all() and len(sub) == len(sample)
    assert all(len(s.split(";")) == TOP_K for s in sub["smiles"])
    path = os.path.join(OUT_DIR, "submission.csv")
    sub.to_csv(path, index=False)
    cnt = np.array([hi - lo for lo, hi in n10])
    print(f"\ntest molecules: {len(sub)}; library candidates within 10 ppm: median {np.median(cnt):.0f}, "
          f"none for {np.mean(cnt == 0):.1%}, fewer than 25 for {np.mean(cnt < TOP_K):.1%}")
    print("saved:", path, f"(total {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
