# CASMI26 notebook: local runs, ablation and first submission

Notebook: `12.5/notebookf467cca2ca.ipynb` (not modified).
Machine: spark-ec04 (NVIDIA GB10, 20 cores, 121 GB RAM). Dates: 5–6 Dec 2026.

## Summary

- The notebook now runs outside Kaggle, unchanged, through a small runner script. All 8 ablation
  configs were trained on the real competition data (2.54M spectra), 10 epochs each.
- Validation loss and actual molecule identification do not rank the configs the same way.
  On retrieval, the measure the competition scores, **A5_no_dropout** is clearly best:
  MRR@25 0.289 on held-out validation molecules, against 0.254 for the baseline.
- A first submission file exists: `runs/kaggle_submission/submission.csv`. It has 400 molecules
  with 25 ranked SMILES each, in the `sample_submission.csv` format.
- **Main limitation:** the submission only proposes molecules that appear in the training set.
  If the test molecules are new structures, which the competition suggests, few or none of the
  correct answers can be in these lists. A larger candidate library is the next step.

## 1. Running the notebook locally

The notebook was written for Kaggle (`/kaggle/input`, `/kaggle/working`, `!pip install`).
`run_notebook.py` runs its code cells in order and, in memory only:

- points the data folder and the output folder at local paths
- skips the `!pip` / `%pip` lines and the Kaggle file-listing cell
- saves plots as PNG files instead of displaying them
- reads `EPOCHS` (number of epochs), `CONFIGS` (which ablations to run) and `NUM_WORKERS`
  (background data-loading processes) from the environment

`NUM_WORKERS` only moves batch preparation to background processes. The order of training
examples still comes from the main process, so training is the same as in the notebook.

## 2. Before the real data: synthetic test and MassSpecGym

The competition data needs a Kaggle login, so two stand-ins were used first.

**Synthetic smoke test.** A small fake dataset in the notebook's format, all 8 configs for
2 epochs. This only showed that the code runs end to end on this machine.

**MassSpecGym.** A public spectral library: 231k spectra, positive mode only, about a tenth of
the competition's size. It was converted to the notebook's format. All 8 configs were trained
for 20 epochs (1 h 18 min) and then scored on retrieval against MassSpecGym's official
candidate lists for its test fold (2,998 molecules).

| Config | Val loss rank | Retrieval MRR@25 (same-mass candidates, per molecule) |
|---|---|---|
| A5_no_dropout | 6 of 8 | **0.097** (best) |
| A0_baseline | 4 of 8 | 0.091 |
| A4_no_batchnorm | 8 of 8 | 0.076 (worst) |
| random ranking | n/a | 0.015 |

This showed for the first time that validation loss is a poor guide for choosing a model.
Averaging a molecule's spectra before ranking helped slightly (baseline MRR@25 0.084 → 0.091),
so the submission does the same.

## 3. Ablation on the real competition data

The files arrived over VS Code: `train.parquet` (3.03 GB, 2,539,608 spectra, 275,810
molecules), `test.parquet` (1,213 spectra, 400 molecules) and `sample_submission.csv`.

**What happened to the run:**

1. The first full run, 8 configs × 20 epochs one after another, was on course to finish at
   about 09:20 the next day. The GPU was only about 38% busy, because the notebook prepares
   every batch in the main thread (`num_workers=0`).
2. Configs were then run as 4 parallel jobs with background data loading. The GPU reached
   about 92% and throughput roughly tripled. (The first launch crashed within two minutes
   because of a runner bug, which was fixed.)
3. Training was cut to **10 epochs per config**. Validation loss had flattened by epoch 7–8,
   and the 10-epoch scores below confirm that little was lost. All 8 configs, including the
   baseline, were retrained on the same 10-epoch schedule. The partial 20-epoch baseline run is
   kept in `runs/kaggle_A0_stopped_after_11ep/` for reference only.
4. All 8 configs finished between 17:30 and 20:47 (about 3 h 15 min).

| Config | Best val loss | Best epoch |
|---|---|---|
| A5_no_dropout | **0.3491** | 9 |
| A6_one_block | 0.3500 | 10 |
| A1_onehot | 0.3502 | 9 |
| A0_baseline | 0.3505 | 9 |
| A3_no_residual | 0.3505 | 10 |
| A7_four_blocks | 0.3511 | 8 |
| A2_no_categories | 0.3576 | 9 |
| A4_no_batchnorm | 0.3586 | 5 |

Removing batch norm or the adduct/ionization/instrument inputs clearly hurts. The middle five
are within 0.0012 of each other from one run each, so they can't be told apart on loss.

## 4. Submission pipeline (`make_submission.py`)

For each molecule:

1. **Predict a fingerprint:** average the model's predicted 2048-bit Morgan fingerprint
   probabilities over all of the molecule's spectra (1–9 per test molecule).
2. **Neutral mass:** precursor m/z minus the adduct mass. The test set uses only 7 simple
   adducts, all of which appear in training.
3. **Candidates:** training-set molecules whose exact mass is within 10 ppm. If fewer than 25
   qualify, wider windows fill the remaining places, always ranked below the tighter window.
4. **Rank** the candidates by cosine similarity between the predicted fingerprint and each
   candidate's fingerprint, and write the top 25 SMILES joined by `;`.

**Model choice on validation.** The notebook's held-out validation molecules were used:
26,940 molecules and 213,472 spectra, keeping only the 7 adducts that occur in test. These
molecules are in the candidate library, but the model never trained on their spectra. For
98.6% of them, the true molecule lies within 10 ppm of the computed neutral mass.

| Option | MRR@25 | hit@1 | hit@25 |
|---|---|---|---|
| **A5_no_dropout** | **0.289** | **17.3%** | **72.3%** |
| A0_baseline | 0.254 | 14.6% | 68.3% |
| A7_four_blocks | 0.253 | 14.4% | 68.0% |
| A1_onehot | 0.253 | 14.4% | 67.9% |
| mean of all 8 models | 0.250 | 14.2% | 67.8% |
| A6_one_block | 0.249 | 14.1% | 67.4% |
| A3_no_residual | 0.247 | 14.0% | 67.2% |
| A2_no_categories | 0.233 | 12.9% | 65.6% |
| A4_no_batchnorm | 0.210 | 11.3% | 62.1% |

A5_no_dropout leads the others by 0.035 MRR. That gap is far larger than the differences in
validation loss and agrees with MassSpecGym, so it is likely real. A5_no_dropout was used for
the submission.

**Submission checks.** 400 rows in the same order as `sample_submission.csv`, 25 distinct
SMILES per row, and all 10,000 SMILES parse in RDKit. Every test molecule had library
candidates within 10 ppm (median 78), and 15.5% had fewer than 25, so wider windows filled
their remaining places.

## 5. Caveats

- **Validation assumes the answer is in the library; the test set may not.** Validation
  molecules are in the candidate pool by construction. Enveda describes the test set as about
  400 unpublished molecules, possibly new structures. Any test molecule that is not in the
  training set cannot score with this library, so the leaderboard score could be far below
  0.289, possibly close to 0.
- **Competition rules were not checked.** It is still unknown whether external data, such as a
  PubChem or COCONUT candidate library or MassSpecGym spectra, is allowed, and whether the
  final submission must run inside a Kaggle notebook with limits on time and internet.
- **Single runs.** Each config was trained once with seed 42, so small differences are noise.
- **Precursor errors.** About 1% of training spectra have precursor errors above 2,800 ppm,
  probably mislabeled. Such molecules can't be found by a ppm window.

## 6. Suggested next steps

1. Read the competition rules, in particular on external data and notebook-only submissions.
2. If allowed, add a large external candidate library filtered by mass (PubChem, COCONUT for
   natural products) and rank it with the same model.
3. Train directly for ranking, for example with a contrastive loss between spectra and
   candidate fingerprints, instead of per-bit fingerprint loss.
4. Retrain A5_no_dropout on all training molecules, including the validation split, before
   the final submission.

## 7. Check: did parallel training or the 10-epoch cut change anything?

Two checks, both answered no.

**Same-seed comparison.** `A0_baseline` ran first both in the original serial run (alone on the
GPU, `num_workers=0`, as the notebook is written) and in parallel job g1 (`num_workers=3`,
GPU shared with three other jobs). Same seed and position, so same initialization and data
order. Epoch 1 matched to five decimals, training losses matched to four decimals in every
epoch, and validation losses differed by at most ±0.0007, which is ordinary GPU floating-point
nondeterminism. This ±0.0005 noise is as large as the gaps between the five middle configs in
Section 3, so those configs cannot be separated by loss.

**A5_no_dropout under the notebook's exact conditions.** 20 epochs, alone on the GPU, serial,
no data workers (run `kaggle_A5_20ep`, finished 23:23 on 6 Dec, 2 h 1 min). Then both A5
checkpoints were scored on validation retrieval (`runs/kaggle_submission_A5compare/`).

| A5_no_dropout | Best val loss | Best epoch | Val MRR@25 | hit@1 | hit@25 |
|---|---|---|---|---|---|
| 10 epochs, parallel job | 0.34909 | 9 | 0.2893 | 17.3% | 72.3% |
| 20 epochs, serial, alone | 0.34891 | 12 | 0.2914 | 17.5% | 72.3% |
| average of both | – | – | 0.2913 | 17.5% | 72.3% |

After epoch 8 the serial run's validation loss only wobbles between 0.3489 and 0.3498 while
training loss keeps falling, so epochs 11–20 add nothing but mild overfitting. The +0.002
MRR is within run-to-run noise (the two runs had different initializations, so this is also a
seed-variance estimate). The ablation ranking of Section 3 stands.

The 20-epoch checkpoint scored best on validation and was used for a second submission,
`runs/kaggle_submission_A5compare/submission.csv`; the first submission is unchanged. The two
files share 90% of their 25-candidate lists but **disagree on the top-1 candidate for 26% of
test molecules**: two statistically indistinguishable models order near-identical-mass
candidates differently. For a final submission, averaging several seeds should give more
stable rankings than any single checkpoint (the 2-model average lost nothing on validation).

## 8. Seed ensemble (7 Dec, 00:25–03:03)

Four more A5_no_dropout models, 10 epochs each, model seeds 1–4, trained as four parallel
jobs (~9.5 min/epoch each, done by 02:02). Only the model initialization and batch order were
reseeded; the train/validation molecule split kept `SEED = 42`, so all six A5 checkpoints are
scored on the same validation molecules and none has seen their spectra.

| A5_no_dropout checkpoint | Val MRR@25 | hit@1 | hit@25 |
|---|---|---|---|
| seed 1, 10 ep | 0.2929 | 17.6% | 72.6% |
| seed 42, serial 20 ep | 0.2914 | 17.5% | 72.3% |
| average of all 6 | 0.2905 | 17.4% | 72.2% |
| seed 42, parallel 10 ep | 0.2893 | 17.3% | 72.3% |
| seed 2, 10 ep | 0.2880 | 17.2% | 72.1% |
| seed 3, 10 ep | 0.2875 | 17.3% | 71.9% |
| seed 4, 10 ep | 0.2814 | 16.7% | 71.2% |

**Seed variance is 0.0115 MRR** across six runs, about five times the estimate in Section 7,
which was based on two runs. Consequences: the A5-vs-baseline gap (0.035) is 3× the seed
spread and stands; anything within ~0.01 is noise, which includes the whole middle of the
Section 3 table and the 10-vs-20-epoch question.

The 6-model average did not beat the best single seed on validation, but "best of six" on the
same validation set is a winner's-curse pick; the average is above the mean seed (0.2884) and
cannot draw an unlucky seed. The two differ by 0.002, below anything validation or a
400-molecule test set can resolve. Both submission files were written so Kaggle can decide:

- `runs/kaggle_submission_ensemble/submission.csv` — single best seed (seed 1)
- `runs/kaggle_submission_ensemble_avg6/submission.csv` — 6-model average

Top-1 agreement between submissions: single models agree with each other on 70–76% of test
molecules; the average agrees with each single model on 79–82%, as a consensus model should.

**Bottom line.** Offline validation can rank configs when they differ by more than ~0.01 MRR
and confirms the model ranks real signal. It cannot say what the leaderboard score will be,
because that depends on whether the test molecules are in the candidate library at all
(Section 5). One Kaggle submission answers that question; no further offline work can.

## 9. COCONUT candidate library (7 Dec, 14:48–15:26)

The competition allows public external data (rules checked by Adrita, 7 Dec), so the candidate
pool was extended with COCONUT, the open natural-products database (December 2026 release,
738,793 rows, 477,220 unique InChIKey14 after RDKit parsing; `build_library.py`). Each
molecule's InChIKey14, exact mass and Morgan fingerprint were recomputed with the same RDKit
code as for the training molecules. `make_submission.py` merges such files with the training
molecules via `EXTRA_LIBRARY` (training wins on duplicate keys). The 6-model A5 ensemble was
fixed with `CHOOSE`, so the only change from Section 8 is the pool.

| | Training molecules only | + COCONUT |
|---|---|---|
| Library size | 275,810 | 726,797 (+450,987 new) |
| Test candidates within 10 ppm (median) | 78 | 107 |
| Test molecules with < 25 candidates | 15.5% | 8.2% |
| Validation MRR@25 (ensemble) | 0.2905 | 0.2498 |
| hit@1 / hit@25 | 17.4% / 72.2% | 14.3% / 67.8% |

- Only **9.5% of the training molecules are in COCONUT** (and 5.5% of COCONUT is in training).
  The competition's molecules are mostly not natural-product-database compounds, so COCONUT
  probably covers few test molecules unless Enveda's test compounds differ from the public
  training spectra.
- The 0.04 MRR drop on validation is a pure cost by construction (validation molecules were
  already in the pool; only distractors were added). The benefit, covering test molecules that
  are not in the training set, cannot be measured offline.
- The resulting submission (`runs/kaggle_submission_coconut/submission.csv`) differs little
  from the training-only one: 96.5% of top-1 picks unchanged, 2.8% of molecules now have a
  COCONUT molecule first, about 10% of the 25 slots are COCONUT molecules.

Submitting both the training-only and the COCONUT file to Kaggle answers the coverage question
directly. If coverage is the problem, PubChem (broad coverage, but thousands of candidates
within 10 ppm instead of ~100) is the next step; its distractor cost will be much larger than
COCONUT's, so it is worth building only after the first leaderboard numbers.

An implementation note for anyone extending this: `np.isin` on arrays of Python strings falls
back to an O(n·m) loop (the first COCONUT run hung for 30 min on it); `pd.Index(...).isin`
is hash-based and takes well under a second.

## Files

All paths are relative to `12.5/local/`.

| Path | What |
|---|---|
| `run_notebook.py` | runs the notebook's cells with the local patches |
| `make_submission.py` | validation retrieval, model choice, `submission.csv` |
| `make_massspecgym.py`, `eval_retrieval.py` | MassSpecGym conversion and retrieval benchmark |
| `make_synthetic.py` | synthetic smoke-test data |
| `runs/kaggle_10ep/ablation_results_all.csv` | real-data ablation table (checkpoints in `g1`–`g4`) |
| `runs/kaggle_submission/submission.csv` | first submission (10-epoch A5) |
| `runs/kaggle_submission/validation_retrieval.csv` | validation retrieval table, all 8 configs |
| `runs/kaggle_submission_A5compare/submission.csv` | current submission (20-epoch serial A5) |
| `runs/kaggle_submission_A5compare/validation_retrieval.csv` | 10-epoch vs 20-epoch A5 |
| `runs/kaggle_A5_20ep_serial/` | the 20-epoch serial A5 checkpoint |
| `chain_a5_eval.sh` | the unattended wait-then-evaluate job used for Section 7 |
| `runs/kaggle_A5_seeds/seed1..4/` | the four seed checkpoints (Section 8) |
| `runs/kaggle_submission_ensemble/` | six-checkpoint validation table; submission from the best single seed |
| `runs/kaggle_submission_ensemble_avg6/submission.csv` | submission from the 6-model average |
| `chain_ensemble_eval.sh` | the unattended job used for Section 8 |
| `build_library.py` | SMILES table → candidate-library .npz (Section 9) |
| `data/library/coconut_2026_12.npz` | COCONUT library, 477,220 molecules, 173 MB (not in the tarball) |
| `runs/kaggle_submission_coconut/` | validation table and submission with the merged library |
| `runs/massspecgym/` | MassSpecGym ablation and retrieval results |
| `logs/` | full log of every run |

**Reproduce** (from `12.5/local/`, with `~/venvs/main` and the data in `../train/`):

```bash
# one job per group of configs, 10 epochs, 3 data workers each
~/bin/job kaggle_10ep_1 env DATA_DIR=$PWD/../train OUT_DIR=runs/kaggle_10ep/g1 \
    CONFIGS=A0_baseline,A1_onehot EPOCHS=10 NUM_WORKERS=3 \
    ~/venvs/main/bin/python $PWD/run_notebook.py
# ... g2..g4 with the other configs, then:
~/bin/job kaggle_submit env DATA_DIR=$PWD/../train OUT_DIR=runs/kaggle_submission \
    CKPT_DIR=runs/kaggle_10ep ~/venvs/main/bin/python $PWD/make_submission.py
```
