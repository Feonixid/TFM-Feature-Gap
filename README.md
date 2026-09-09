# TFM-Feature-Gap

Code and data for *"Does the Latest Generation of Tabular Foundation Models
Close the Feature-Engineering Gap? A Re-Evaluation Against Real Kaggle
Leaderboards."*

## TL;DR

We benchmark LightGBM, TabPFN-3, and TabICL v2 on four real, closed Kaggle
competitions, with and without feature engineering, and compare each
model's score against the competition's actual leaderboard. The answer to
"do tabular foundation models close the feature-engineering gap" is: it
depends on the dataset. TFMs clearly close it on House Prices (top 11%
with zero feature engineering), LightGBM clearly wins on Porto Seguro (top
18% vs. bottom 12-13% for both TFMs), and nobody gets close to the top on
Santander, consistent with that competition's winning solutions depending
on a specific, non-generic insight. Full results and discussion are in the
paper.

## What's in this repo

| File | What it is |
|---|---|
| `tfm_feature_gap.pdf` / `tfm_feature_gap.tex` | The paper |
| `tfm_vs_gbm_benchmark.py` | The full benchmark pipeline. Paste into one Kaggle notebook cell and run (see header comment for setup steps). Produces `tfm_vs_gbm_results.csv`. |
| `tfm_vs_gbm_results.csv` | Raw per-dataset/variant/model results from the run reported in the paper. |
| `make_figures.py` | Regenerates both figures in the paper from `tfm_vs_gbm_results.csv` and the leaderboard CSVs below. |
| `fig_fe_delta.png`, `fig_leaderboard_percentile.png` | The two figures, already generated. |
| `*-leaderboard-*/` (4 folders) | Kaggle's exported leaderboard CSVs for each of the four competitions, downloaded directly from each competition's Leaderboard tab. |

## Reproducing this from scratch

1. Run `tfm_vs_gbm_benchmark.py` in a Kaggle notebook (GPU T4x2, the four
   competitions attached as data — see the script's header comment for
   exact steps). This regenerates `tfm_vs_gbm_results.csv`.
2. Download each competition's leaderboard CSV from its Leaderboard tab on
   Kaggle and place it in the matching folder here (or update the paths in
   `make_figures.py` if you rename them).
3. `python make_figures.py` to regenerate both figures.
4. `pdflatex tfm_feature_gap.tex` (run twice for cross-references) to
   rebuild the PDF.

No step requires re-downloading model weights beyond what step 1 already
does automatically (TabPFN-3 and TabICL v2 checkpoints are pulled from
Hugging Face Hub on first use inside the notebook).

## Known limitations (see paper for full discussion)

- The feature-engineering budget applied in the "engineered" condition is
  generic and uniform across all four datasets, not a bespoke,
  competition-winning pipeline.
- TabPFN-3 has no result on Santander in either condition — it failed with
  a `NotImplementedError` from an fp16/QR-decomposition incompatibility in
  PyTorch, encountered before that bug was diagnosed and fixed in the
  script for future runs (see the comment on `run_tabpfn` in
  `tfm_vs_gbm_benchmark.py`).
- TabFM (Google, released June 2026) could not be evaluated at all — it
  fails to import in a stock Kaggle environment due to a `flax`/`jax`
  version incompatibility (`AttributeError: Module flax.nnx has no
  attribute 'dataclass'`), which persisted across reinstall attempts.
- Leaderboard-percentile comparisons use cross-validated training-set
  scores, not actual submissions scored against each competition's true
  held-out test set.

## License

See `LICENSE`.
