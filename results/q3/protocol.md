# Q3 frozen analysis and validation contract

Status: specified before fitting; seed 2027. One row remains one original model record.

## Scope and claim ceiling

- Implement Q3(a)--(c) only. Findings describe associations in the supplied notable-model sample, not causal efficiency effects or a census of AI.
- Preserve original model names and row indices. Do not explode domains, organizations, papers, or model families into observations.
- Openness is exactly `is_open_weights`: True, False, or Unknown. It denotes released weights, not an assertion of fully open source. Unknown is never recoded as False.
- All parameter/compute/cost logarithms are base 10 and require strictly positive observed values. Cost is exclusively `training_compute_cost_2023_usd`.
- Do not combine training-dataset sizes across modalities. Because the table lacks a reliable unit field, raw dataset size is excluded from the primary distance metric; report its availability by domain instead of pretending it is a common physical quantity.

## Q3(a): frontier-label recognition

- Outcome: the supplied `is_frontier_model` Boolean. Allowed predictors: log10 parameters, log10 training FLOP, publication year in five-year units, primary domain, normalized organization type, and the three-level openness variable.
- Explicitly prohibited predictors: model name, source link/title, notability criteria, label synonyms, citations, implied tokens, or any direct/indirect copy of the target. Base-model and source identifiers may be used only to keep related records in the same validation group.
- Median imputation with missing indicators and continuous scaling are fitted inside each training fold. Domain pooling uses the eight domains explicitly named in the problem, with remaining known domains pooled as Other and absent values as Unknown; one-hot reference categories are fixed in advance. No deletion solely for missing predictors in the primary classifier.
- Validation groups are connected components of shared canonical source URLs and named base-model relations. Primary validation: five outer stratified-group folds; three inner stratified-group folds select L2 penalty C from {0.1, 1, 10} by average precision. A weighted logistic classifier uses class_weight=balanced; an otherwise identical unweighted classifier is a comparator. Threshold 0.5 is fixed in advance.
- Metrics: average precision (primary; compare to observed positive prevalence), ROC-AUC, balanced accuracy, recall, precision, F1, specificity, confusion counts, and Brier score. Balanced weighting changes probability calibration: do not describe the weighted score as a calibrated deployment probability.
- Uncertainty: 500 group-bootstrap resamples of the held-out outer-fold predictions; these are conditional performance intervals, not repetitions of the complete nested training procedure.
- Temporal stress test: train through 2022, test 2023--2026; purge training families linked to the test set; tune only within the remaining training records. This is distinct from group-CV, not another random split.
- Reporting-process sensitivity: repeat nested group validation on records with both positive observed parameters and compute, keeping the same six-policy training-only selection. This tests whether apparent recognition depends predominantly on disclosure missingness; report the changed sample prevalence rather than treating its AP as directly comparable across populations.
- Interpretation: refit the weighted penalized model using group-CV-selected C. Report odds ratios per tenfold parameter/compute increase, per five publication years, and categorical contrasts, with 200 fixed-C group-bootstrap percentile intervals. These are penalized descriptive associations, not unpenalized hypothesis-test estimates.

## Q3(b): interpretable clustering

- Primary clustering uses complete positive parameter, compute, and constant-2023-USD cost observations. Standardize the three logarithms, then run K-means with n_init=50 for k=2,...,6.
- Select the maximum-silhouette solution among candidates whose smallest cluster contains at least eight records; if none qualifies, report the failure rather than concealing small clusters.
- Report k-wise silhouette/inertia/minimum cluster size, raw-unit medians, publication years, domain/organization composition, and separate True/False/Unknown weight-access counts. Assign presentation labels by ascending centroid mean, not by guessed model classes.
- Stability: 100 resamples of 80% of eligible rows without replacement, refitting scaling and K-means in each resample; compare full-sample predictions to the reference with adjusted Rand index (ARI). These quantify algorithm/sample stability, not generalizability to undisclosed-cost models.
- Sensitivities: remove cost on the same sample and select k again; also fit the parameter/compute-only complete sample. Report chosen k and ARI on common records. Explain selection and correlated-feature limitations.

## Q3(c): compute at a comparable parameter scale

- Include only explicitly True/False openness records with positive observed parameters and training compute. Retain Unknown domain/organization as separate categories, and do not impute core scale measures.
- Primary equation: log10(C) = intercept + beta_N*(log10(N)-9) + beta_O*Open + beta_NO*Open*(log10(N)-9) + year/5 + domain fixed effects + organization-type fixed effects + error.
- Domain categories with fewer than 15 records in the analysis sample are pooled as Other. Organization types are summarized by the presence of Industry/Academia, retaining Other and Unknown.
- Primary intervals use source/base-family-clustered covariance; HC3 is a sensitivity. At fixed N, the open/non-open compute ratio is 10^[beta_O + beta_NO*(log10(N)-9)], with confidence limits transformed from the corresponding linear contrast.
- Report pointwise 95% intervals at three prespecified positions (low endpoint, midpoint, high endpoint) of the intersection of each openness group's 10th--90th log-parameter interval. Also report the 1-billion-parameter contrast if supported. Do not extrapolate a blanket efficiency conclusion outside shared scale support.
- Sensitivities: HC3 covariance, publication >=2016, non-finetuned records, Language primary domain, Confident/Likely compute estimates, and shared central scale support. Report sample sizes and matched-scale ratios for every estimable specification, including contrary results.
- Answer the substantive question using the direction and uncertainty of these conditional ratios. Parameter count is not capability, total parameters are not active parameters, and the comparison does not establish causal training efficiency.

## Figures and deliverables

- Reproducible entry point: `python analysis/q3.py` from the repository root. Write only `results/q3/` and the assigned Q3 code/body paths.
- Quantitative, single-panel figures: held-out precision-recall evidence; standardized cluster profiles; conditional compute-ratio evidence. Use Python/matplotlib only, restrained color, 300 dpi PNG plus editable PDF, underlying CSV and same-basename meta.json. Metadata records source SHA256, row filters, units, transformations, uncertainty, sample counts, seed, and claim boundary.
- Classifier figure compares weighted and unweighted held-out precision-recall curves to prevalence; cluster figure shows log-standardized centroids (not mixed raw units); ratio figure shows a conditional estimate and pointwise 95% interval over shared scale support.
- Validate leakage guards, row accounting, group isolation, numerical transformations, confusion totals, output finiteness and figure triplets. Inspect rendered figures. English `paper/q3.tex` must fit within four pages under a standard 11-point, one-inch-margin article layout and use repository-root-relative asset paths.
- No criterion is a promise of a favorable result. Report weak discrimination, unstable clusters, wide intervals, or inconclusive group differences when observed. After ten consecutive no-gain attempts, change the model family rather than repeat the same search.

## Requested parallel batch ablations (specified before fitting)

- Run one parallel batch per decision; do not sequentially invent candidates after seeing results. Save all candidates in `ablation.csv`, including failures and contrary results. Within-family comparisons share observations, folds, and metrics.
- Classification imbalance, six candidates: unweighted; balanced; positive-class weights 2, 4, 16, 32 (negative weight 1). Each tunes the same C grid. Within every outer training fold, adopt a candidate over balanced only if its inner average precision improves by at least 0.01 and its inner recall falls by no more than 0.05. Report nested selection performance separately from each fixed-policy comparator. The final policy is chosen from training-only group CV, not outer held-out scores.
- Cluster geometry, six candidates: K-means with standard scaling; robust scaling; min-max scaling; standard scaling plus row normalization (chord/cosine geometry); robust scaling plus row normalization; average-linkage Manhattan clustering after standard scaling. Each evaluates k=2,...,6, the same >=8 minimum size, and silhouette in the same reference standardized-log Euclidean geometry. Compare 30 resample-ARI medians. Adopt an alternative only for >=0.02 silhouette improvement with stability no more than 0.05 below baseline; otherwise retain standard K-means. Run the full 100-resample stability assessment on the selected method. For linkage, out-of-sample stability labels use nearest within-cluster medians in Manhattan geometry.
- Compute relationship, seven candidates: additive OLS; interaction OLS; quadratic-by-openness OLS; median additive regression; median interaction regression; 0.25-quantile interaction regression; 0.75-quantile interaction regression. Use identical five held-out family folds, mean absolute log10-compute error as the common metric, and RMSE as secondary. Require >=2% MAE improvement over interaction OLS before adopting an alternative as a supplementary predictor. Preserve interaction OLS as the prespecified mean-association estimand; disclose when an alternate conditional-quantile target or curvature is not interchangeable with that estimand. The best ablation score is exploratory selection evidence, not an independently validated selected-model performance claim.
