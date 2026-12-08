"""Execute ../notebookf467cca2ca.ipynb top to bottom as a script, without modifying it.

Patches applied in memory only:
  - DATA_DIR and /kaggle/working point at local folders
  - shell/magic lines (! pip ..., %pip ...) and cell 0 (Kaggle input listing) are skipped
  - display() -> print(), plt.show() -> save PNG into OUT_DIR/figures
  - NUM_EPOCHS and the set of ablation configs come from the environment

env:
  DATA_DIR   folder with train.parquet, test.parquet, sample_submission.csv (required)
  OUT_DIR    where checkpoints, results CSV and figures go (required)
  EPOCHS     epochs per experiment (default: notebook's 20)
  CONFIGS    comma-separated ablation names, e.g. A0_baseline (default: all)
  NUM_WORKERS DataLoader worker processes (default: notebook's 0)
  MODEL_SEED  reseed RNGs just before training (model init, batch order); split unchanged
"""
import builtins
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "..", "notebookf467cca2ca.ipynb")

DATA_DIR = os.path.abspath(os.environ["DATA_DIR"])
OUT_DIR = os.path.abspath(os.environ["OUT_DIR"])
EPOCHS = os.environ.get("EPOCHS")
CONFIGS = os.environ.get("CONFIGS")
os.makedirs(os.path.join(OUT_DIR, "figures"), exist_ok=True)

_fig_n = [0]


def _show(*a, **k):
    _fig_n[0] += 1
    path = os.path.join(OUT_DIR, "figures", f"fig{_fig_n[0]:02d}.png")
    plt.savefig(path, dpi=100)
    plt.close("all")
    print(f"[runner] figure saved: {path}")


plt.show = _show


def patch(i, src):
    lines = [l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))]
    src = "\n".join(lines)
    src = src.replace(
        'DATA_DIR = "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"',
        f"DATA_DIR = {DATA_DIR!r}")
    src = src.replace("/kaggle/working", OUT_DIR)
    if EPOCHS:
        src = src.replace("NUM_EPOCHS = 20", f"NUM_EPOCHS = {int(EPOCHS)}")
    if os.environ.get("NUM_WORKERS"):
        # background batch preparation; sample order still comes from the main process
        n = int(os.environ["NUM_WORKERS"])
        src = src.replace("num_workers=0,", f"num_workers={n}, persistent_workers={n > 0},")
    if i == 38 and CONFIGS:  # filter just before the training loop (cell 31 uses A0_baseline)
        keep = [c.strip() for c in CONFIGS.split(",")]
        src = f"ablation_configs = {{k: ablation_configs[k] for k in {keep!r}}}\n" + src
    if i == 38 and os.environ.get("MODEL_SEED"):
        # reseed model init + batch order only; the molecule split (cell 14) keeps SEED = 42
        ms = int(os.environ["MODEL_SEED"])
        src = (f"random.seed({ms}); np.random.seed({ms}); torch.manual_seed({ms}); "
               f"torch.cuda.manual_seed_all({ms}); print('[runner] MODEL_SEED', {ms})\n" + src)
    # an except-block left empty by stripping a %pip line would not parse
    if src.rstrip().endswith("except ImportError:"):
        src += "\n    pass"
    return src


def main(stop_before=None):
    """Run the cells; with stop_before=N, stop before code cell N and return the namespace."""
    nb = json.load(open(NB))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__", "display": builtins.print}
    for i, c in enumerate(cells):
        if i == 0:
            continue
        if stop_before is not None and i >= stop_before:
            return g
        src = patch(i, "".join(c["source"]))
        if not src.strip():
            continue
        t = time.time()
        print(f"\n[runner] ===== cell {i} =====", flush=True)
        exec(compile(src, f"<cell {i}>", "exec"), g)
        print(f"[runner] cell {i} done in {time.time() - t:.1f}s", flush=True)
    print("\n[runner] notebook finished", flush=True)


if __name__ == "__main__":
    sys.exit(main())
