# Q3 reproducible results

Run from the repository root:

```text
python -B analysis/q3.py
```

The entry point needs numpy, pandas, scipy, scikit-learn >=1.6, statsmodels, matplotlib, joblib, and threadpoolctl. It writes only this results directory. Source and protocol hashes, versions and seed are in `run_manifest.json`. The immutable analysis unit is one original model record; see `row_groups.csv` for the reproducible family grouping.

## Results and decision rationale

- Frontier recognition: 1,102 records and 124 positives. Nested family-group validation selects balanced logistic in every outer fold; final C=0.1. AP=0.540 (conditional group-bootstrap 95% interval 0.440--0.636), AUC=0.865 (0.795--0.920), recall=0.823, precision=0.336, balanced accuracy=0.808 at threshold 0.5. The unweighted model has slightly higher AP (0.550) but recall only 0.306. None of the six weighting policies meets the prespecified training-only AP/recall improvement rule over balanced. Reported scores are not calibrated probabilities.
- Temporal stress test: 640 training records through 2022; 30 additional old records purged for shared test families. Among 432 test records from 2023--2026 (27 positives), AP=0.389 and AUC=0.691. Its training-only policy selection chooses positive weight 32 and C=10; this is a separate fitted model, not a test-set retuning of the group-CV fit.
- Reporting sensitivity: observed-positive parameter/compute records number 481, with 94 positives (prevalence 0.195). The same nested selection yields AP=0.797 and AUC=0.946. Because both cohort and prevalence change, this is not a like-for-like performance improvement. Missingness remains informative in the all-record fit: missing compute OR=0.047. Model recognition and disclosure processes are not independent.
- Clustering: only 157 records have positive disclosed parameters, compute and constant-2023-USD compute cost. Standardized-log K-means, k=2, has silhouette 0.470. Six geometry batches each test k=2..6; none delivers the required silhouette gain of 0.02 with acceptable stability. Manhattan average linkage is explicitly rejected because no tested k keeps every cluster >=8 records. Median 100-resample ARI is 0.975 (5th--95th percentiles 0.949--1). The clusters contain 92 lower-resource and 65 higher-resource records, not intrinsically open/closed classes. Two-feature clustering on all 481 observed-scale rows gives ARI=-0.017 on the primary sample, so disclosed-cost stability must not be generalized to the full population. Dataset size is excluded from mixed-modality distances because units are not aligned.
- Compute comparison: 401 explicitly open/non-open records with positive measured scale attributes (221 open, 180 non-open; 339 families). The adjusted interaction OLS estimates an open/non-open compute ratio 1.61 (pointwise 95% CI 0.956--2.71) at 5.63 billion total parameters. The interaction coefficient is -0.120, p=0.114. This does not support a general lower-compute claim for open weights. At one billion parameters the ratio is 1.98 (1.05--3.74). Sensitivities and shared-support endpoints are supplied without suppressing contrary or inconclusive estimates.
- Seven relationship candidates use identical family folds. The best exploratory MAE is 0.834 for quadratic-interaction OLS versus 0.842 for prespecified interaction OLS, a 0.92% gain below the 2% adoption threshold. Interaction OLS is retained, and conditional quantiles are not silently substituted for the mean-association estimand.

`ablation.csv` contains all 19 decision-level candidates (6 weighting, 6 geometry, 7 relationship), their common within-family metrics and adoption reasons. `clustering_all_k_candidates.csv` additionally preserves every geometry-by-k comparison. This is a prespecified parallel batch, not an open-ended optimization loop.

## Output map

| File family | Purpose |
|---|---|
| `protocol.md` | Before-fit data definitions, metrics, leakage exclusions, selection rules and claim ceiling |
| `classification_*.csv/json` | Held-out/temporal predictions, confusion metrics, intervals, folds, ORs and specifications |
| `clustering_*.csv/json` | All candidate k, row labels, profiles, composition, resampling stability and sensitivities |
| `comparison_*.csv/json` | Complete observed sample, coefficients, fixed-scale contrasts, sensitivity fits, ablations and OOF predictions |
| `q3_*.png/pdf/svg/csv/meta.json` | Three editable, source-traceable quantitative figures; PNGs are 300 dpi |
| `numbers.tex`, `cluster_table.tex`, `sensitivity_table.tex` | Automatically generated manuscript values and complete tabular environments |
| `validation.json`, `run_warnings.json` | Programmatic row/leakage/output checks and fitting warnings |
| `q3_layout_check.tex/pdf` | Standalone 11-point, one-inch-margin layout validation; compile from repository root |

The English manuscript is `paper/q3.tex`, uses repository-root-relative asset paths, and fits four pages in the standalone layout check. The coordinator owns compilation of `paper/main.tex`; no other task's source is modified here.

## Interpretation and QA

The results are conditional on the provided notable-model selection. Weight openness is not full open source; total parameters are not active parameters or matched capability; the compute ratio is not a causal efficiency estimate. Implied tokens and notability criteria never enter the classifier. All preprocessing/weight/C choices in the primary classifier are made within training folds; related sources and named base models are group-purged.

Figure source validation has no failures. Its generic warnings are deliberate: the requested deliverable is a 300-dpi PNG plus editable PDF/SVG, not a 600-dpi TIFF submission; 6.4-inch canvases fit the MCM report rather than a journal column; random-number use only resamples supplied observations and does not synthesize data. All three figures are single quantitative panels (multi-panel alignment not applicable). Final PDF glyph and rendered-collision audits, PNG inspection and page count are recorded in `self_check.json`.
