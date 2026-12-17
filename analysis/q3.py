"""Reproduce Q3 from the repository root: python analysis/q3.py."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import warnings
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer, OneHotEncoder, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "q3"
SOURCE = ROOT / "notable_ai_models(1950-2026).csv"
SEED = 2027
DOMAIN_LEVELS = [
    "Language", "Vision", "Multimodal", "Image generation", "Games",
    "Biology", "Speech", "Robotics", "Other", "Unknown",
]
ORG_LEVELS = ["Industry only", "Academia only", "Industry-academia", "Other", "Unknown"]
NUMERIC = ["log_parameters", "log_compute", "year_5"]
CATEGORICAL = ["domain_group", "organization_group", "open_group"]
COLORS = {"weighted": "#356B8C", "unweighted": "#B97843", "neutral": "#777777"}
SOURCE_HASH = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
WEIGHTING_SPECS = ["unweighted", "balanced", "positive2", "positive4", "positive16", "positive32"]
CLUSTER_SPECS = ["standard", "robust", "minmax", "standard_cosine", "robust_cosine", "manhattan_linkage"]


def write_json(name, payload):
    path = OUTPUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def save_csv(name, frame):
    frame.to_csv(OUTPUT / name, index=False, float_format="%.12g")


def organization_group(value):
    if pd.isna(value):
        return "Unknown"
    tokens = {part.strip() for part in str(value).split(";")}
    industry = "Industry" in tokens
    academia = "Academia" in tokens
    if industry and academia:
        return "Industry-academia"
    if industry:
        return "Industry only"
    if academia:
        return "Academia only"
    return "Other"


def canonical_source(url):
    parsed = urlsplit(url.rstrip(".,)"))
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    if host in {"arxiv.org", "export.arxiv.org"}:
        path = re.sub(r"^/(pdf|abs)/", "/abs/", path)
        path = re.sub(r"\.pdf$", "", path)
        path = re.sub(r"v\d+$", "", path)
        host = "arxiv.org"
    return host + path


def related_groups(frame):
    parents = list(range(len(frame)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        root_first, root_second = find(first), find(second)
        parents[max(root_first, root_second)] = min(root_first, root_second)

    source_owner = {}
    model_owner = {str(value).strip().casefold(): index for index, value in enumerate(frame.model)}
    for index, record in frame.iterrows():
        for source in re.findall(r"https?://[^\s;]+", str(record.link)):
            key = canonical_source(source)
            if key in source_owner:
                union(index, source_owner[key])
            else:
                source_owner[key] = index
        if pd.notna(record.base_model):
            base = str(record.base_model).strip().casefold()
            key = "base:" + base
            if base in model_owner:
                union(index, model_owner[base])
            if key in source_owner:
                union(index, source_owner[key])
            else:
                source_owner[key] = index
    return np.array([find(index) for index in range(len(frame))])


def prepare():
    frame = pd.read_csv(SOURCE)
    frame.insert(0, "row_id", np.arange(len(frame)))
    assert len(frame) == 1102 and frame.model.nunique() == 1102
    frame["open_group"] = frame.is_open_weights.map({True: "True", False: "False"}).fillna("Unknown")
    frame["domain_group"] = frame.primary_domain.where(frame.primary_domain.isin(DOMAIN_LEVELS[:-2]), "Other")
    frame.loc[frame.primary_domain.isna(), "domain_group"] = "Unknown"
    frame["organization_group"] = frame.organization_type.map(organization_group)
    for target, source in [
        ("log_parameters", "parameters"),
        ("log_compute", "training_compute_flop"),
        ("log_cost", "training_compute_cost_2023_usd"),
    ]:
        frame[target] = np.log10(frame[source].where(frame[source] > 0))
    frame["year_5"] = (frame.publication_year - 2010) / 5
    frame["family_group"] = related_groups(frame)
    assert not frame.is_frontier_model.isna().any()
    save_csv("row_groups.csv", frame[["row_id", "model", "family_group", "open_group"]])
    availability = frame.groupby("primary_domain", dropna=False).agg(
        records=("model", "size"), dataset_size_observed=("training_dataset_size", "count")
    ).reset_index()
    availability["unit_warning"] = "Modality-specific units; not used in a cross-modality distance"
    save_csv("dataset_size_availability.csv", availability)
    return frame


def classifier(weighted):
    if weighted is True or weighted == "balanced":
        class_weight = "balanced"
    elif weighted is False or weighted == "unweighted":
        class_weight = None
    else:
        class_weight = {0: 1.0, 1: float(str(weighted).removeprefix("positive"))}
    numerical = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = OneHotEncoder(
        categories=[DOMAIN_LEVELS, ORG_LEVELS, ["False", "True", "Unknown"]],
        drop="first", handle_unknown="ignore", sparse_output=False,
    )
    transform = ColumnTransformer([
        ("numeric", numerical, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("features", transform),
        ("logistic", LogisticRegression(
            C=1, class_weight=class_weight,
            solver="lbfgs", max_iter=3000, tol=1e-7, random_state=SEED,
        )),
    ])


def select_classifier(features, labels, groups, weighted, seed):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    splits = list(splitter.split(features, labels, groups))
    for train, valid in splits:
        assert set(groups[train]).isdisjoint(groups[valid])
        assert len(np.unique(labels[train])) == len(np.unique(labels[valid])) == 2
    search = GridSearchCV(
        classifier(weighted), {"logistic__C": [0.1, 1.0, 10.0]},
        scoring={"ap": "average_precision", "recall": "recall"}, refit="ap",
        cv=splits, n_jobs=1, error_score="raise",
    )
    search.fit(features, labels)
    recall = float(search.cv_results_["mean_test_recall"][search.best_index_])
    return search.best_estimator_, float(search.best_params_["logistic__C"]), float(search.best_score_), recall


def select_imbalance_batch(features, labels, groups, seed):
    fits = Parallel(n_jobs=6, prefer="threads")(
        delayed(select_classifier)(features, labels, groups, weighting, seed)
        for weighting in WEIGHTING_SPECS
    )
    results = dict(zip(WEIGHTING_SPECS, fits))
    baseline = results["balanced"]
    acceptable = [
        name for name, result in results.items()
        if result[2] >= baseline[2] + 0.01 and result[3] >= baseline[3] - 0.05
    ]
    selected = max(acceptable, key=lambda name: results[name][2]) if acceptable else "balanced"
    return results, selected


def classification_metrics(labels, scores):
    predictions = scores >= 0.5
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    return {
        "n": int(len(labels)), "positive": int(np.sum(labels)),
        "prevalence": float(np.mean(labels)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "specificity": float(true_negative / (true_negative + false_positive)),
        "brier": float(brier_score_loss(labels, scores)),
        "tn": int(true_negative), "fp": int(false_positive),
        "fn": int(false_negative), "tp": int(true_positive),
    }


def bootstrap_metrics(labels, scores, groups, repetitions=500):
    random = np.random.default_rng(SEED + 11)
    unique = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique}
    values = []
    for _ in range(repetitions):
        indices = np.concatenate([members[group] for group in random.choice(unique, len(unique), replace=True)])
        if len(np.unique(labels[indices])) < 2:
            continue
        values.append(classification_metrics(labels[indices], scores[indices]))
    intervals = []
    for metric in ["average_precision", "roc_auc", "balanced_accuracy", "recall", "precision", "f1", "brier"]:
        lower, upper = np.quantile([record[metric] for record in values], [0.025, 0.975])
        intervals.append({"metric": metric, "lower_95": lower, "upper_95": upper, "bootstrap_resamples": len(values)})
    return pd.DataFrame(intervals)


def coefficient_units(estimator):
    names = estimator.named_steps["features"].get_feature_names_out()
    coefficients = estimator.named_steps["logistic"].coef_[0].copy()
    numerical = estimator.named_steps["features"].named_transformers_["numeric"]
    scales = numerical.named_steps["scale"].scale_
    coefficients[:len(scales)] /= scales
    return dict(zip(names, coefficients))


def fit_classification(frame):
    features = frame[NUMERIC + CATEGORICAL]
    labels = frame.is_frontier_model.astype(int).to_numpy()
    groups = frame.family_group.to_numpy()
    forbidden = {"model", "notability_criteria", "is_frontier_model", "citations", "implied_training_tokens", "base_model", "link"}
    assert set(features.columns).isdisjoint(forbidden)
    splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(features, labels, groups))
    prediction_frame = frame[["row_id", "model", "family_group"]].copy()
    prediction_frame["label"] = labels
    prediction_frame["fold"] = -1
    metric_rows, tuning_rows, interval_frames = [], [], []
    precision_recall_data = []
    all_scores = {name: np.full(len(frame), np.nan) for name in WEIGHTING_SPECS + ["selected"]}
    fold_selections = []
    for fold, (train, valid) in enumerate(splits, 1):
        assert set(groups[train]).isdisjoint(groups[valid])
        fitted_batch, selected = select_imbalance_batch(
            features.iloc[train], labels[train], groups[train], SEED + fold
        )
        prediction_frame.loc[valid, "fold"] = fold
        for name, (fitted, penalty, inner_ap, inner_recall) in fitted_batch.items():
            scores = fitted.predict_proba(features.iloc[valid])[:, 1]
            all_scores[name][valid] = scores
            fold_metrics = classification_metrics(labels[valid], scores)
            tuning_rows.append({"classifier": name, "fold": fold, "selected_C": penalty, "inner_average_precision": inner_ap, "inner_recall": inner_recall, **fold_metrics})
        all_scores["selected"][valid] = all_scores[selected][valid]
        fold_selections.append({"fold": fold, "selected_policy": selected})
        print(f"Q3a outer fold {fold}: selected {selected}; AP={average_precision_score(labels[valid], all_scores['selected'][valid]):.3f}", flush=True)
    for name, scores in all_scores.items():
        assert np.isfinite(scores).all()
        prediction_frame[name + "_score"] = scores
        if name not in ["selected", "balanced", "unweighted"]:
            continue
        metric_rows.append({"validation": "Nested group CV", "classifier": name, **classification_metrics(labels, scores)})
        intervals = bootstrap_metrics(labels, scores, groups)
        intervals.insert(0, "classifier", name)
        interval_frames.append(intervals)
        precision, recall, _ = precision_recall_curve(labels, scores)
        precision_recall_data.append(pd.DataFrame({"classifier": name, "recall": recall, "precision": precision}))

    test = frame.publication_year.ge(2023).to_numpy()
    test_groups = set(groups[test])
    train = frame.publication_year.le(2022).to_numpy() & ~frame.family_group.isin(test_groups).to_numpy()
    assert set(groups[train]).isdisjoint(groups[test])
    temporal_batch, temporal_policy = select_imbalance_batch(features.loc[train], labels[train], groups[train], SEED + 100)
    temporal_estimator, temporal_penalty, _, _ = temporal_batch[temporal_policy]
    temporal_scores = temporal_estimator.predict_proba(features.loc[test])[:, 1]
    metric_rows.append({"validation": "Train <=2022; test 2023-2026", "classifier": "selected", **classification_metrics(labels[test], temporal_scores)})
    temporal_rows = frame.loc[test, ["row_id", "model", "family_group", "publication_year"]].copy()
    temporal_rows["label"] = labels[test]
    temporal_rows["score"] = temporal_scores
    save_csv("classification_temporal_predictions.csv", temporal_rows)

    observed = frame.loc[frame[["log_parameters", "log_compute"]].notna().all(axis=1)].copy()
    observed_features = observed[NUMERIC + CATEGORICAL]
    observed_labels = observed.is_frontier_model.astype(int).to_numpy()
    observed_groups = observed.family_group.to_numpy()
    observed_scores = np.full(len(observed), np.nan)
    observed_splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_observed, valid_observed) in enumerate(observed_splits.split(observed_features, observed_labels, observed_groups), 1):
        observed_batch, observed_policy = select_imbalance_batch(
            observed_features.iloc[train_observed], observed_labels[train_observed], observed_groups[train_observed], SEED + fold
        )
        observed_model = observed_batch[observed_policy][0]
        observed_scores[valid_observed] = observed_model.predict_proba(observed_features.iloc[valid_observed])[:, 1]
    observed_metrics = classification_metrics(observed_labels, observed_scores)
    metric_rows.append({"validation": "Nested group CV; positive observed scale", "classifier": "selected", **observed_metrics})
    observed_predictions = observed[["row_id", "model", "family_group"]].copy()
    observed_predictions["label"] = observed_labels
    observed_predictions["score"] = observed_scores
    save_csv("classification_observed_scale_predictions.csv", observed_predictions)

    final_batch, final_policy = select_imbalance_batch(features, labels, groups, SEED + 200)
    fitted, final_penalty, final_inner_ap, _ = final_batch[final_policy]
    ablation_rows = []
    for name in WEIGHTING_SPECS:
        result = final_batch[name]
        ablation_rows.append({
            "decision": "classification_imbalance", "candidate": name,
            "n": len(frame), "common_metric": "Held-out group-CV average precision (higher better)",
            "score": average_precision_score(labels, all_scores[name]),
            "secondary_metric": "Recall at threshold 0.5", "secondary_score": recall_score(labels, all_scores[name] >= 0.5),
            "inner_selection_average_precision": result[2], "inner_selection_recall": result[3],
            "selected_C": result[1], "adopted": name == final_policy,
            "reason": "Training-only >=0.01 AP gain and <=0.05 recall loss required versus balanced; nested selection scored separately",
        })
    save_csv("classification_ablation.csv", pd.DataFrame(ablation_rows))
    reference_coefficients = coefficient_units(fitted)
    random = np.random.default_rng(SEED + 300)
    unique = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique}
    bootstrap_coefficients = []
    for repetition in range(200):
        indices = np.concatenate([members[group] for group in random.choice(unique, len(unique), replace=True)])
        estimate = clone(fitted).fit(features.iloc[indices], labels[indices])
        bootstrap_coefficients.append(coefficient_units(estimate))
        if (repetition + 1) % 50 == 0:
            print(f"Q3a odds-ratio bootstrap {repetition + 1}/200", flush=True)
    coefficient_table = []
    for term, coefficient in reference_coefficients.items():
        samples = [record[term] for record in bootstrap_coefficients if term in record]
        lower, upper = np.quantile(samples, [0.025, 0.975])
        coefficient_table.append({
            "term": term, "coefficient_original_predictor_units": coefficient,
            "odds_ratio": np.exp(coefficient), "lower_95": np.exp(lower), "upper_95": np.exp(upper),
            "bootstrap_resamples": len(samples),
            "reference": "Domain=Language; organization=Industry only; openness=False",
        })
    save_csv("classification_metrics.csv", pd.DataFrame(metric_rows))
    save_csv("classification_metric_intervals.csv", pd.concat(interval_frames, ignore_index=True))
    save_csv("classification_folds.csv", pd.DataFrame(tuning_rows))
    save_csv("classification_oof_predictions.csv", prediction_frame)
    save_csv("classification_odds_ratios.csv", pd.DataFrame(coefficient_table))
    save_csv("q3_classification_pr.csv", pd.concat(precision_recall_data, ignore_index=True))
    write_json("classification_specification.json", {
        "features": NUMERIC + CATEGORICAL, "forbidden_features": sorted(forbidden),
        "groups": int(len(unique)), "largest_group": int(frame.groupby("family_group").size().max()),
        "final_C": final_penalty, "final_policy": final_policy, "final_inner_average_precision": final_inner_ap,
        "outer_fold_selected_policies": fold_selections, "temporal_policy": temporal_policy,
        "temporal_C": temporal_penalty, "temporal_train_n": int(train.sum()),
        "temporal_test_n": int(test.sum()),
        "temporal_purged_training_rows": int((frame.publication_year.le(2022).to_numpy() & ~train).sum()),
        "threshold": 0.5,
        "OR_interval": "200 family-bootstrap percentile intervals, selected C fixed",
        "performance_interval": "500 family bootstrap resamples of fixed held-out predictions",
        "probability_warning": "Class-reweighted scores are not calibrated deployment probabilities",
    })
    return pd.DataFrame(metric_rows), pd.DataFrame(coefficient_table)


class ClusterEstimate:
    def __init__(self, labels, centers, metric):
        self.labels_ = labels
        self.cluster_centers_ = centers
        self.metric = metric

    def predict(self, values):
        return np.argmin(cdist(values, self.cluster_centers_, metric=self.metric), axis=1)


def cluster_scaler(configuration):
    if configuration.startswith("robust"):
        scaler = RobustScaler()
    elif configuration == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
    if configuration.endswith("cosine"):
        return Pipeline([("scale", scaler), ("row_normalize", Normalizer())])
    return scaler


def fit_cluster(values, configuration, clusters, seed):
    scaler = cluster_scaler(configuration).fit(values)
    scaled = scaler.transform(values)
    if configuration == "manhattan_linkage":
        labels = AgglomerativeClustering(n_clusters=clusters, metric="manhattan", linkage="average").fit_predict(scaled)
        centers = np.array([np.median(scaled[labels == label], axis=0) for label in range(clusters)])
        metric = "cityblock"
    else:
        model = KMeans(n_clusters=clusters, n_init=50, random_state=seed).fit(scaled)
        labels, centers, metric = model.labels_, model.cluster_centers_, "euclidean"
    return scaler, ClusterEstimate(labels, centers, metric)


def cluster_candidates(values, configuration="standard"):
    reference_scaled = StandardScaler().fit_transform(values)
    rows, fits = [], {}
    for clusters in range(2, 7):
        scaler, fitted = fit_cluster(values, configuration, clusters, SEED)
        minimum_size = int(np.bincount(fitted.labels_).min())
        rows.append({
            "configuration": configuration, "k": clusters, "silhouette": silhouette_score(reference_scaled, fitted.labels_),
            "reference_inertia": float(sum(np.square(reference_scaled[fitted.labels_ == label] - reference_scaled[fitted.labels_ == label].mean(axis=0)).sum() for label in np.unique(fitted.labels_))),
            "minimum_cluster_size": minimum_size,
            "eligible": minimum_size >= 8,
        })
        fits[clusters] = (scaler, fitted)
    table = pd.DataFrame(rows)
    eligible = table.loc[table.eligible]
    if eligible.empty:
        return None, None, table, None
    selected = int(eligible.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
    scaler, fitted = fits[selected]
    return scaler, fitted, table, selected


def evaluate_cluster_configuration(values, configuration):
    scaler, fitted, candidates, selected = cluster_candidates(values, configuration)
    if selected is None:
        return {"configuration": configuration, "status": "No k meets minimum cluster size", "candidates": candidates}
    random = np.random.default_rng(SEED + 410)
    stability = []
    for repetition in range(30):
        indices = random.choice(len(values), size=int(np.floor(0.8 * len(values))), replace=False)
        subset_scaler, subset_fit = fit_cluster(values[indices], configuration, selected, SEED + repetition)
        predicted = subset_fit.predict(subset_scaler.transform(values))
        stability.append(adjusted_rand_score(fitted.labels_, predicted))
    return {
        "configuration": configuration, "status": "Estimated", "scaler": scaler,
        "fit": fitted, "candidates": candidates, "selected": selected,
        "silhouette": float(candidates.loc[candidates.k.eq(selected), "silhouette"].iloc[0]),
        "stability_ari_median": float(np.median(stability)),
    }


def fit_clustering(frame):
    columns = ["log_parameters", "log_compute", "log_cost"]
    eligible = frame[columns].notna().all(axis=1)
    sample = frame.loc[eligible].copy()
    values = sample[columns].to_numpy()
    evaluations = Parallel(n_jobs=6, prefer="threads")(
        delayed(evaluate_cluster_configuration)(values, configuration) for configuration in CLUSTER_SPECS
    )
    evaluated = {record["configuration"]: record for record in evaluations}
    baseline = evaluated["standard"]
    if baseline["status"] != "Estimated":
        raise RuntimeError("Prespecified standard K-means has no admissible partition")
    acceptable = [record for record in evaluations if record["status"] == "Estimated"
                  and record["silhouette"] >= baseline["silhouette"] + 0.02
                  and record["stability_ari_median"] >= baseline["stability_ari_median"] - 0.05]
    chosen = max(acceptable, key=lambda record: record["silhouette"]) if acceptable else baseline
    configuration = chosen["configuration"]
    scaler, fitted, candidates, selected = chosen["scaler"], chosen["fit"], chosen["candidates"], chosen["selected"]
    ablations = []
    for record in evaluations:
        ablations.append({
            "decision": "cluster_geometry", "candidate": record["configuration"], "n": len(values),
            "status": record["status"], "common_metric": "Silhouette in reference z-log Euclidean geometry (higher better)",
            "score": record.get("silhouette"), "secondary_metric": "Median 30-resample adjusted Rand index",
            "secondary_score": record.get("stability_ari_median"), "selected_k": record.get("selected"),
            "adopted": record["configuration"] == configuration,
            "reason": ">=0.02 silhouette gain and <=0.05 median-ARI loss required versus standard K-means; minimum cluster size 8",
        })
    save_csv("clustering_ablation.csv", pd.DataFrame(ablations))
    save_csv("clustering_all_k_candidates.csv", pd.concat([record["candidates"] for record in evaluations], ignore_index=True))
    reference_scaled = StandardScaler().fit_transform(values)
    reference_centers = np.array([reference_scaled[fitted.labels_ == label].mean(axis=0) for label in range(selected)])
    order = np.argsort(reference_centers.mean(axis=1))
    mapping = {int(original): rank + 1 for rank, original in enumerate(order)}
    sample["cluster"] = [mapping[int(label)] for label in fitted.labels_]
    save_csv("clustering_candidates.csv", candidates)
    save_csv("clustering_assignments.csv", sample[[
        "row_id", "model", "family_group", "cluster", "publication_year", "primary_domain", "organization_group",
        "open_group", "parameters", "training_compute_flop", "training_compute_cost_2023_usd",
    ]])
    profile_rows = []
    for label, records in sample.groupby("cluster"):
        profile_rows.append({
            "cluster": int(label), "n": int(len(records)),
            "median_year": float(records.publication_year.median()),
            "median_parameters": float(records.parameters.median()),
            "median_compute_flop": float(records.training_compute_flop.median()),
            "median_cost_2023_usd": float(records.training_compute_cost_2023_usd.median()),
            "open_true": int(records.open_group.eq("True").sum()),
            "open_false": int(records.open_group.eq("False").sum()),
            "open_unknown": int(records.open_group.eq("Unknown").sum()),
            "modal_domain": str(records.primary_domain.mode().iloc[0]),
            "modal_organization": str(records.organization_group.mode().iloc[0]),
            "year_min": int(records.publication_year.min()), "year_max": int(records.publication_year.max()),
        })
    profiles = pd.DataFrame(profile_rows)
    save_csv("clustering_profiles.csv", profiles)
    save_csv("clustering_domain_composition.csv", pd.crosstab(sample.cluster, sample.primary_domain.fillna("Unknown")).reset_index())
    save_csv("clustering_organization_composition.csv", pd.crosstab(sample.cluster, sample.organization_group).reset_index())
    centers = []
    for original, label in mapping.items():
        for index, column in enumerate(columns):
            centers.append({"cluster": label, "feature": column, "standardized_centroid": reference_centers[original, index]})
    save_csv("q3_cluster_profiles.csv", pd.DataFrame(centers).sort_values(["cluster", "feature"]))
    random = np.random.default_rng(SEED + 400)
    stability = []
    for repetition in range(100):
        indices = random.choice(len(values), size=int(np.floor(0.8 * len(values))), replace=False)
        subset_scaler, subset_model = fit_cluster(values[indices], configuration, selected, SEED + repetition)
        labels = subset_model.predict(subset_scaler.transform(values))
        stability.append({"resample": repetition + 1, "sample_size": len(indices), "ari": adjusted_rand_score(fitted.labels_, labels)})
    stability_frame = pd.DataFrame(stability)
    save_csv("clustering_stability.csv", stability_frame)
    sensitivity_rows = []
    for name, records in [
        ("Remove cost, same complete-cost sample", sample),
        ("Parameter/compute observed, including missing cost", frame.loc[frame[["log_parameters", "log_compute"]].notna().all(axis=1)]),
    ]:
        other_values = records[["log_parameters", "log_compute"]].to_numpy()
        other_scaler, other_fit, other_candidates, other_selected = cluster_candidates(other_values, configuration)
        if other_selected is None:
            raise RuntimeError("Selected cluster geometry is not estimable in a prespecified sensitivity sample")
        common_labels = other_fit.predict(other_scaler.transform(sample[["log_parameters", "log_compute"]].to_numpy()))
        sensitivity_rows.append({
            "specification": name, "n": len(records), "selected_k": other_selected,
            "ari_on_primary_sample": adjusted_rand_score(fitted.labels_, common_labels),
            "selected_silhouette": float(other_candidates.loc[other_candidates.k.eq(other_selected), "silhouette"].iloc[0]),
        })
    save_csv("clustering_sensitivities.csv", pd.DataFrame(sensitivity_rows))
    summary = {
        "eligible_n": int(len(sample)), "excluded_n": int(len(frame) - len(sample)),
        "selected_k": selected, "selected_geometry": configuration, "features": columns,
        "selected_silhouette": float(candidates.loc[candidates.k.eq(selected), "silhouette"].iloc[0]),
        "stability_ari_median": float(stability_frame.ari.median()),
        "stability_ari_q05": float(stability_frame.ari.quantile(0.05)),
        "stability_ari_q95": float(stability_frame.ari.quantile(0.95)),
        "log_feature_correlations": sample[columns].corr().to_dict(),
        "dataset_size_policy": "Excluded from primary distances because a shared measurement-unit field is absent",
        "inference_boundary": "Observed-cost subset only; stable partitions are not necessarily natural classes",
    }
    write_json("clustering_summary.json", summary)
    print(f"Q3b n={len(sample)}, k={selected}, silhouette={summary['selected_silhouette']:.3f}, median stability ARI={summary['stability_ari_median']:.3f}", flush=True)
    return summary, profiles


def compute_ratio(fitted, log_parameters):
    terms = list(fitted.params.index)
    contrast = np.zeros(len(terms))
    contrast[terms.index("open_flag")] = 1
    contrast[terms.index("param_center:open_flag")] = log_parameters - 9
    estimate = float(contrast @ fitted.params)
    variance = float(contrast @ fitted.cov_params() @ contrast)
    standard_error = np.sqrt(max(variance, 0))
    return {
        "log10_parameters": float(log_parameters), "parameters": float(10 ** log_parameters),
        "log10_ratio": estimate, "standard_error": float(standard_error),
        "compute_ratio": float(10 ** estimate),
        "lower_95": float(10 ** (estimate - norm.ppf(0.975) * standard_error)),
        "upper_95": float(10 ** (estimate + norm.ppf(0.975) * standard_error)),
    }


def comparison_ablation(sample, formula, reference):
    additive = formula.replace("param_center * open_flag", "param_center + open_flag")
    quadratic = formula.replace("param_center * open_flag", "(param_center + I(param_center ** 2)) * open_flag")
    specifications = [
        ("OLS_additive", additive, None), ("OLS_interaction", formula, None),
        ("OLS_quadratic_interaction", quadratic, None),
        ("Median_additive", additive, 0.5), ("Median_interaction", formula, 0.5),
        ("Q25_interaction", formula, 0.25), ("Q75_interaction", formula, 0.75),
    ]
    splits = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED + 500).split(sample, groups=sample.family_group))

    def evaluate(specification):
        name, model_formula, quantile = specification
        scores = np.full(len(sample), np.nan)
        fold_rows = []
        for fold, (train, valid) in enumerate(splits, 1):
            assert set(sample.iloc[train].family_group).isdisjoint(sample.iloc[valid].family_group)
            if quantile is None:
                fitted = smf.ols(model_formula, data=sample.iloc[train]).fit()
            else:
                fitted = smf.quantreg(model_formula, data=sample.iloc[train]).fit(q=quantile, max_iter=10000, p_tol=1e-7)
            scores[valid] = fitted.predict(sample.iloc[valid])
            fold_rows.append({
                "candidate": name, "fold": fold, "n_valid": len(valid),
                "mae_log10_compute": mean_absolute_error(sample.iloc[valid].log_compute, scores[valid]),
                "rmse_log10_compute": float(np.sqrt(mean_squared_error(sample.iloc[valid].log_compute, scores[valid]))),
            })
        assert np.isfinite(scores).all()
        return {
            "candidate": name, "formula": model_formula, "quantile": quantile,
            "score": float(mean_absolute_error(sample.log_compute, scores)),
            "secondary_score": float(np.sqrt(mean_squared_error(sample.log_compute, scores))),
            "predictions": scores, "fold_rows": fold_rows,
        }

    results = Parallel(n_jobs=7, prefer="threads")(delayed(evaluate)(specification) for specification in specifications)
    by_name = {record["candidate"]: record for record in results}
    baseline = by_name["OLS_interaction"]
    best = min(results, key=lambda record: record["score"])
    adopted = best if best["score"] <= baseline["score"] * 0.98 else baseline
    ablation_rows = []
    prediction_rows = sample[["row_id", "model", "family_group", "log_compute"]].copy()
    for record in results:
        prediction_rows[record["candidate"]] = record["predictions"]
        ablation_rows.append({
            "decision": "compute_relationship", "candidate": record["candidate"], "n": len(sample),
            "common_metric": "Five-family-fold MAE in log10 compute (lower better)",
            "score": record["score"], "secondary_metric": "RMSE in log10 compute", "secondary_score": record["secondary_score"],
            "adopted": record["candidate"] == adopted["candidate"],
            "relative_MAE_gain_over_interaction_OLS": 1 - record["score"] / baseline["score"],
            "reason": ">=2% MAE gain required for supplementary prediction; interaction OLS retained for its prespecified mean-association estimand",
        })
    save_csv("comparison_ablation.csv", pd.DataFrame(ablation_rows))
    save_csv("comparison_ablation_folds.csv", pd.DataFrame([fold for record in results for fold in record["fold_rows"]]))
    save_csv("comparison_ablation_predictions.csv", prediction_rows)
    if adopted["quantile"] is None:
        full_model = smf.ols(adopted["formula"], data=sample).fit()
    else:
        full_model = smf.quantreg(adopted["formula"], data=sample).fit(q=adopted["quantile"], max_iter=10000, p_tol=1e-7)
    controls = sample.iloc[[0]].copy()
    controls["param_center"] = reference - 9
    controls["open_flag"] = 0
    closed_prediction = float(full_model.predict(controls).iloc[0])
    controls["open_flag"] = 1
    open_prediction = float(full_model.predict(controls).iloc[0])
    summary = {
        "selected_supplementary_predictor": adopted["candidate"],
        "selected_mae": adopted["score"], "baseline_interaction_ols_mae": baseline["score"],
        "relative_mae_gain": float(1 - adopted["score"] / baseline["score"]),
        "reference_log10_parameters": reference,
        "supplementary_open_nonopen_ratio": float(10 ** (open_prediction - closed_prediction)),
        "primary_mean_association": "Prespecified OLS interaction retained; quantile estimands are not silently substituted",
        "selection_warning": "Ablation winner score is exploratory, not an independent test of the selected candidate",
    }
    write_json("comparison_ablation_winner.json", summary)
    return summary


def fit_comparison(frame):
    mask = frame.open_group.isin(["True", "False"]) & frame[["log_parameters", "log_compute"]].notna().all(axis=1)
    sample = frame.loc[mask].copy()
    sample["open_flag"] = sample.open_group.eq("True").astype(int)
    sample["param_center"] = sample.log_parameters - 9
    counts = sample.primary_domain.value_counts()
    retained = counts[counts >= 15].index
    sample["regression_domain"] = sample.primary_domain.where(sample.primary_domain.isin(retained), "Other")
    sample.loc[sample.primary_domain.isna(), "regression_domain"] = "Unknown"
    for column in ["regression_domain", "organization_group"]:
        sample[column] = pd.Categorical(sample[column], categories=sorted(sample[column].unique()))
    group_ranges = sample.groupby("open_group").log_parameters.quantile([0.1, 0.9]).unstack()
    lower = float(group_ranges[0.1].max())
    upper = float(group_ranges[0.9].min())
    assert lower < upper
    reference = (lower + upper) / 2
    formula = "log_compute ~ param_center * open_flag + year_5 + C(regression_domain) + C(organization_group)"
    ablation_summary = comparison_ablation(sample, formula, reference)
    fitted = smf.ols(formula, data=sample).fit(cov_type="cluster", cov_kwds={"groups": sample.family_group.to_numpy()})
    assert np.linalg.matrix_rank(fitted.model.exog) == fitted.model.exog.shape[1]
    intervals = fitted.conf_int()
    coefficients = pd.DataFrame({
        "term": fitted.params.index, "coefficient": fitted.params.to_numpy(),
        "standard_error": fitted.bse.to_numpy(), "p_value": fitted.pvalues.to_numpy(),
        "lower_95": intervals.iloc[:, 0].to_numpy(), "upper_95": intervals.iloc[:, 1].to_numpy(),
    })
    save_csv("comparison_coefficients.csv", coefficients)
    curve = pd.DataFrame([compute_ratio(fitted, value) for value in np.linspace(lower, upper, 161)])
    curve["n_open"] = int(sample.open_flag.sum())
    curve["n_nonopen"] = int(len(sample) - sample.open_flag.sum())
    save_csv("q3_compute_ratio.csv", curve)
    contrasts = []
    for position, value in [("Low shared-support endpoint", lower), ("Shared-support midpoint", reference), ("High shared-support endpoint", upper)]:
        contrasts.append({"position": position, **compute_ratio(fitted, value)})
    if lower <= 9 <= upper:
        contrasts.append({"position": "One billion parameters", **compute_ratio(fitted, 9)})
    save_csv("comparison_contrasts.csv", pd.DataFrame(contrasts))
    sensitivity_rows = []
    specifications = [
        ("Primary family-cluster covariance", sample, "cluster"),
        ("HC3 covariance", sample, "HC3"),
        ("Publication >=2016", sample.loc[sample.publication_year.ge(2016)], "cluster"),
        ("Exclude finetuned models", sample.loc[~sample.is_finetune], "cluster"),
        ("Language only", sample.loc[sample.primary_domain.eq("Language")], "cluster"),
        ("Confident or Likely compute estimates", sample.loc[sample.confidence.isin(["Confident", "Likely"])], "cluster"),
        ("Shared central parameter support", sample.loc[sample.log_parameters.between(lower, upper)], "cluster"),
    ]
    for name, records, covariance in specifications:
        if len(records) < 30 or records.open_flag.nunique() < 2:
            sensitivity_rows.append({"specification": name, "status": "Insufficient sample", "n": len(records)})
            continue
        model = smf.ols(formula, data=records)
        if covariance == "cluster":
            estimate = model.fit(cov_type="cluster", cov_kwds={"groups": records.family_group.to_numpy()})
        else:
            estimate = model.fit(cov_type="HC3")
        sensitivity_rows.append({
            "specification": name, "status": "Estimated", "n": len(records),
            "n_open": int(records.open_flag.sum()), "n_nonopen": int(len(records) - records.open_flag.sum()),
            "groups": int(records.family_group.nunique()),
            "r_squared": float(estimate.rsquared),
            "interaction_coefficient": float(estimate.params["param_center:open_flag"]),
            "interaction_p": float(estimate.pvalues["param_center:open_flag"]),
            **compute_ratio(estimate, reference),
        })
    sensitivity = pd.DataFrame(sensitivity_rows)
    save_csv("comparison_sensitivities.csv", sensitivity)
    sample["fitted_log_compute"] = fitted.fittedvalues
    sample["residual_log_compute"] = fitted.resid
    save_csv("comparison_rows.csv", sample[[
        "row_id", "model", "family_group", "open_group", "publication_year", "primary_domain", "organization_group",
        "parameters", "training_compute_flop", "log_parameters", "log_compute", "regression_domain",
        "fitted_log_compute", "residual_log_compute",
    ]])
    reference_ratio = compute_ratio(fitted, reference)
    summary = {
        "n": len(sample), "n_open": int(sample.open_flag.sum()),
        "n_nonopen": int(len(sample) - sample.open_flag.sum()), "excluded": int(len(frame) - len(sample)),
        "groups": int(sample.family_group.nunique()), "r_squared": float(fitted.rsquared),
        "formula": formula, "covariance": "source/base-family-clustered; normal-reference pointwise intervals",
        "shared_log10_parameter_support": [lower, upper], "reference_contrast": reference_ratio,
        "interaction_coefficient": float(fitted.params["param_center:open_flag"]),
        "interaction_p": float(fitted.pvalues["param_center:open_flag"]),
        "lower_compute_evidence": bool(reference_ratio["upper_95"] < 1),
        "higher_compute_evidence": bool(reference_ratio["lower_95"] > 1),
        "interpretation": "Conditional association at matched total parameter scale, year, domain and organization; not causal or capability-matched efficiency",
        "pointwise_not_simultaneous": True, "ablation": ablation_summary,
    }
    write_json("comparison_summary.json", summary)
    print(f"Q3c n={len(sample)}, open/nonopen ratio={reference_ratio['compute_ratio']:.3g} [{reference_ratio['lower_95']:.3g}, {reference_ratio['upper_95']:.3g}]", flush=True)
    return summary, sensitivity


def export_figure(figure, name, metadata):
    figure.canvas.draw()
    axes = [axis for axis in figure.axes if axis.get_label() != "<colorbar>"]
    write_json(name + ".alignment.json", {
        "status": "NOT APPLICABLE", "reason": "One quantitative panel; no comparable panel pairs",
        "plot_area_count": len(axes),
    })
    assert len(axes) == 1
    figure.savefig(OUTPUT / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT / f"{name}.svg", bbox_inches="tight")
    write_json(name + ".meta.json", {
        "title": metadata.pop("title"), "source": SOURCE.name, "source_sha256": SOURCE_HASH,
        "script": "analysis/q3.py", "command": "python analysis/q3.py", "seed": SEED,
        "source_data": name + ".csv", "formats": ["png", "pdf", "svg"], "dpi": 300,
        "backend": "matplotlib", "archetype": "Single quantitative panel",
        "row_unit": "Original model record", **metadata,
    })
    plt.close(figure)


def make_figures(metrics, cluster_summary, comparison_summary):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.right": False, "axes.spines.top": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
    })
    curves = pd.read_csv(OUTPUT / "q3_classification_pr.csv")
    figure, axis = plt.subplots(figsize=(6.4, 3.1), layout="constrained")
    for name in ["selected", "unweighted"]:
        records = curves.loc[curves.classifier.eq(name)]
        average_precision = float(metrics.loc[metrics.validation.eq("Nested group CV") & metrics.classifier.eq(name), "average_precision"].iloc[0])
        display = "Nested-selected logistic" if name == "selected" else "Unweighted logistic"
        color = COLORS["weighted"] if name == "selected" else COLORS["unweighted"]
        axis.plot(records.recall, records.precision, color=color, linewidth=1.5,
                  label=f"{display}: AP {average_precision:.3f}")
    prevalence = float(metrics.iloc[0].prevalence)
    axis.axhline(prevalence, color=COLORS["neutral"], linestyle="--", linewidth=1,
                 label=f"Prevalence baseline: {prevalence:.3f}")
    axis.set(xlabel="Recall of the supplied frontier label", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    export_figure(figure, "q3_classification_pr", {
        "title": "Held-out frontier-label recognition", "n": int(metrics.iloc[0].n),
        "positive": int(metrics.iloc[0].positive), "validation": "Five outer source/base-family folds; imbalance policy and C selected only by three inner group folds",
        "uncertainty": "Curves pool one held-out score per row; AP intervals are supplied separately in classification_metric_intervals.csv",
        "transform": "Fold-only median imputation and standardization; log10 positive parameters/compute",
        "claim_boundary": "Recognition of a supplied label, not independent capability measurement; balanced scores are not calibrated probabilities",
    })
    centers = pd.read_csv(OUTPUT / "q3_cluster_profiles.csv")
    figure, axis = plt.subplots(figsize=(6.4, 2.8), layout="constrained")
    for label, records in centers.groupby("cluster"):
        ordered = records.set_index("feature").loc[["log_parameters", "log_compute", "log_cost"]]
        axis.plot([0, 1, 2], ordered.standardized_centroid, marker="o", linewidth=1.5, label=f"Cluster {label}")
    axis.axhline(0, color="#AAAAAA", linewidth=0.7, linestyle="--")
    axis.set(xticks=[0, 1, 2], xticklabels=["Parameters", "Training compute", "Cost (2023 USD)"], ylabel="Standardized log10 centroid")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    export_figure(figure, "q3_cluster_profiles", {
        "title": "Technical profiles in the disclosed-cost sample", "n": cluster_summary["eligible_n"],
        "filter": "Complete, strictly positive parameters, training FLOP, training_compute_cost_2023_usd",
        "transform": "Column-wise z scores of log10 measures",
        "uncertainty": "Descriptive centroids, not inferential mean estimates; sample stability assessed separately by 100 resamples",
        "cluster_selection": "Six geometries, k=2..6, common-reference silhouette and stability guard; all clusters >=8 rows",
        "dataset_size": "Excluded from distance because measurement units are modality-specific",
        "claim_boundary": "Partition of observed-cost records, not universal AI model types",
    })
    ratios = pd.read_csv(OUTPUT / "q3_compute_ratio.csv")
    figure, axis = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
    axis.fill_between(ratios.log10_parameters, ratios.lower_95, ratios.upper_95, color="#C6DCE8", alpha=0.85, linewidth=0,
                      label="Pointwise 95% interval")
    axis.plot(ratios.log10_parameters, ratios.compute_ratio, color=COLORS["weighted"], linewidth=1.8, label="Open / non-open compute")
    axis.axhline(1, color="#777777", linestyle="--", linewidth=1, label="Equal compute")
    axis.set(xlabel="Log10 total parameters (shared central scale support)", ylabel="Conditional training-compute ratio", yscale="log")
    axis.set_yticks([0.5, 1, 2, 5])
    axis.yaxis.set_major_formatter(ScalarFormatter())
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    export_figure(figure, "q3_compute_ratio", {
        "title": "Compute at a matched parameter scale", "n": comparison_summary["n"],
        "groups": comparison_summary["groups"], "n_open": comparison_summary["n_open"], "n_nonopen": comparison_summary["n_nonopen"],
        "filter": "Explicit True/False open weights and positive observed parameters and compute",
        "transform": "Interaction OLS in log10 compute and log10 total parameters; year/5, domain and organization controls",
        "uncertainty": "Pointwise 95% intervals from family-clustered covariance; not simultaneous bands or prediction intervals",
        "claim_boundary": "Conditional association in disclosed-scale sample; not causal or capability-matched efficiency",
    })


def tex_number(value):
    if value == 0:
        return "0"
    if abs(value) >= 1e3 or abs(value) < 0.01:
        exponent = int(np.floor(np.log10(abs(value))))
        return rf"{value / 10 ** exponent:.2f}\times10^{{{exponent}}}"
    return f"{value:.3g}"


def write_paper_numbers(metrics, odds_ratios, cluster_summary, profiles, comparison_summary, sensitivities):
    weighted = metrics.loc[metrics.validation.eq("Nested group CV") & metrics.classifier.eq("selected")].iloc[0]
    unweighted = metrics.loc[metrics.validation.eq("Nested group CV") & metrics.classifier.eq("unweighted")].iloc[0]
    temporal = metrics.loc[metrics.validation.eq("Train <=2022; test 2023-2026")].iloc[0]
    observed = metrics.loc[metrics.validation.eq("Nested group CV; positive observed scale")].iloc[0]
    ratio = comparison_summary["reference_contrast"]
    values = {
        "N": int(weighted.n), "Pos": int(weighted.positive), "Prev": f"{weighted.prevalence:.3f}",
        "AP": f"{weighted.average_precision:.3f}", "AUC": f"{weighted.roc_auc:.3f}",
        "Recall": f"{weighted.recall:.3f}", "Precision": f"{weighted.precision:.3f}",
        "BA": f"{weighted.balanced_accuracy:.3f}", "UnweightedAP": f"{unweighted.average_precision:.3f}",
        "UnweightedRecall": f"{unweighted.recall:.3f}", "TemporalAP": f"{temporal.average_precision:.3f}",
        "TemporalAUC": f"{temporal.roc_auc:.3f}", "TemporalN": int(temporal.n), "TemporalPos": int(temporal.positive),
        "ObservedN": int(observed.n), "ObservedPos": int(observed.positive), "ObservedAP": f"{observed.average_precision:.3f}",
        "ObservedAUC": f"{observed.roc_auc:.3f}", "ObservedPrev": f"{observed.prevalence:.3f}",
        "ClusterN": cluster_summary["eligible_n"], "ClusterK": cluster_summary["selected_k"],
        "Silhouette": f"{cluster_summary['selected_silhouette']:.3f}",
        "ARI": f"{cluster_summary['stability_ari_median']:.3f}",
        "ARILow": f"{cluster_summary['stability_ari_q05']:.3f}", "ARIHigh": f"{cluster_summary['stability_ari_q95']:.3f}",
        "ComparisonN": comparison_summary["n"], "OpenN": comparison_summary["n_open"], "NonopenN": comparison_summary["n_nonopen"],
        "Ratio": f"{ratio['compute_ratio']:.3g}", "RatioLow": f"{ratio['lower_95']:.3g}", "RatioHigh": f"{ratio['upper_95']:.3g}",
        "RefParameters": tex_number(ratio["parameters"]),
        "Interaction": f"{comparison_summary['interaction_coefficient']:.3f}",
        "InteractionP": f"{comparison_summary['interaction_p']:.3g}",
        "SupportLow": f"{comparison_summary['shared_log10_parameter_support'][0]:.2f}",
        "SupportHigh": f"{comparison_summary['shared_log10_parameter_support'][1]:.2f}",
        "RSquared": f"{comparison_summary['r_squared']:.3f}",
    }
    for suffix, term in [("ParamOR", "numeric__log_parameters"), ("ComputeOR", "numeric__log_compute"), ("YearOR", "numeric__year_5"), ("OpenOR", "categorical__open_group_True")]:
        record = odds_ratios.loc[odds_ratios.term.eq(term)].iloc[0]
        values[suffix] = f"{record.odds_ratio:.3g}"
        values[suffix + "Low"] = f"{record.lower_95:.3g}"
        values[suffix + "High"] = f"{record.upper_95:.3g}"
    interval_frame = pd.read_csv(OUTPUT / "classification_metric_intervals.csv")
    for name, metric in [("AP", "average_precision"), ("AUC", "roc_auc")]:
        record = interval_frame.loc[interval_frame.classifier.eq("selected") & interval_frame.metric.eq(metric)].iloc[0]
        values[name + "Low"] = f"{record.lower_95:.3f}"
        values[name + "High"] = f"{record.upper_95:.3f}"
    (OUTPUT / "numbers.tex").write_text("\n".join(rf"\newcommand{{\QThree{key}}}{{{value}}}" for key, value in values.items()) + "\n", encoding="utf-8")
    rows = []
    for record in profiles.itertuples():
        rows.append(f"{record.cluster} & {record.n} & {record.median_year:.0f} & ${tex_number(record.median_parameters)}$ & ${tex_number(record.median_compute_flop)}$ & ${tex_number(record.median_cost_2023_usd)}$ & {record.open_true}/{record.open_false}/{record.open_unknown} " + r"\\")
    cluster_header = r"\begin{tabular}{@{}rrrrrrr@{}}\toprule Cluster & $n$ & Year & Parameters & FLOP & Cost (USD) & O/N/U\\\midrule"
    (OUTPUT / "cluster_table.tex").write_text(cluster_header + "\n" + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular}" + "\n", encoding="utf-8")
    compact_names = {
        "Primary family-cluster covariance": "Primary (family-clustered)",
        "HC3 covariance": "HC3 covariance", "Publication >=2016": "Published 2016 or later",
        "Exclude finetuned models": "Exclude fine-tunes", "Language only": "Language only",
        "Confident or Likely compute estimates": "Confident/Likely compute", "Shared central parameter support": "Shared central scale support",
    }
    rows = []
    for record in sensitivities.itertuples():
        if record.status == "Estimated":
            rows.append(f"{compact_names[record.specification]} & {record.n} & {record.compute_ratio:.3g} & [{record.lower_95:.3g}, {record.upper_95:.3g}] " + r"\\")
    sensitivity_header = r"\begin{tabular}{@{}lrrl@{}}\toprule Specification & $n$ & Open/non-open ratio & 95\% interval\\\midrule"
    (OUTPUT / "sensitivity_table.tex").write_text(sensitivity_header + "\n" + "\n".join(rows) + "\n" + r"\bottomrule\end{tabular}" + "\n", encoding="utf-8")


def validate_outputs(frame, metrics, cluster_summary, comparison_summary):
    predictions = pd.read_csv(OUTPUT / "classification_oof_predictions.csv")
    assert predictions.row_id.is_unique and len(predictions) == len(frame)
    assert predictions.groupby("family_group").fold.nunique().max() == 1
    for record in metrics.itertuples():
        assert record.tn + record.fp + record.fn + record.tp == record.n
        assert record.tp + record.fn == record.positive
    comparison = pd.read_csv(OUTPUT / "comparison_rows.csv")
    assert comparison.open_group.isin([True, False, "True", "False"]).all()
    assert (comparison.parameters > 0).all() and (comparison.training_compute_flop > 0).all()
    assert len(comparison) == comparison_summary["n"]
    assert cluster_summary["eligible_n"] + cluster_summary["excluded_n"] == len(frame)
    for name in ["q3_classification_pr", "q3_cluster_profiles", "q3_compute_ratio"]:
        for extension in ["png", "pdf", "csv", "meta.json"]:
            assert (OUTPUT / f"{name}.{extension}").stat().st_size > 0
    write_json("validation.json", {
        "status": "PASS", "original_row_count_preserved": True,
        "feature_leakage_guard": True, "outer_family_isolation": True,
        "confusion_totals_consistent": True, "comparison_core_observed_positive": True,
        "unknown_openness_not_reclassified": True, "figure_triplets_present": True,
        "model_fit_warnings": "See run_warnings.json; rendered layout audited separately",
    })


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / "protocol.md").exists():
        raise RuntimeError("Frozen protocol.md must exist before fitting")
    print("Q3 frozen protocol found; running deterministic analysis", flush=True)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        frame = prepare()
        metrics, odds_ratios = fit_classification(frame)
        cluster_summary, profiles = fit_clustering(frame)
        comparison_summary, sensitivities = fit_comparison(frame)
        ablation_tables = [pd.read_csv(OUTPUT / name) for name in ["classification_ablation.csv", "clustering_ablation.csv", "comparison_ablation.csv"]]
        save_csv("ablation.csv", pd.concat(ablation_tables, ignore_index=True))
        make_figures(metrics, cluster_summary, comparison_summary)
        write_paper_numbers(metrics, odds_ratios, cluster_summary, profiles, comparison_summary, sensitivities)
        validate_outputs(frame, metrics, cluster_summary, comparison_summary)
    write_json("run_warnings.json", [{"category": warning.category.__name__, "message": str(warning.message)} for warning in caught])
    write_json("run_manifest.json", {
        "source": SOURCE.name, "source_sha256": SOURCE_HASH, "seed": SEED,
        "command": "python analysis/q3.py", "row_count": len(frame),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__},
        "protocol_sha256": hashlib.sha256((OUTPUT / "protocol.md").read_bytes()).hexdigest(),
    })
    print("Q3 complete; all numerical validation checks passed", flush=True)


if __name__ == "__main__":
    main()
