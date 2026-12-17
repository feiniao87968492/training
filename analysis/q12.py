"""Reproducible analysis for Problem C Questions 1 and 2."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import chi2_contingency, probplot, spearmanr
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "notable_ai_models(1950-2026).csv"
DICTIONARY_PATH = ROOT / "Data_Dictionary.xlsx"
RESULTS = ROOT / "results" / "q12"
FIGURES = RESULTS / "figures"
RANDOM_STATE = 20261217
VALID_DATE_MIN = pd.Timestamp("1950-07-02")
VALID_DATE_MAX = pd.Timestamp("2026-11-10")


def prepare_directories() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(DATA_PATH)
    dictionary = pd.read_excel(DICTIONARY_PATH, sheet_name="Data Dictionary")
    frame["publication_date_parsed"] = pd.to_datetime(
        frame["publication_date"], errors="coerce"
    )
    frame["year_post2015"] = (frame["publication_year"] > 2015).astype(int)
    frame["openness"] = frame["is_open_weights"].map(
        {True: "Open weights", False: "Closed weights"}
    ).fillna("Unknown")
    frame["primary_domain_filled"] = frame["primary_domain"].fillna("Unknown")
    frame["organization_type_filled"] = frame["organization_type"].fillna("Unknown")
    frame["citation_observed"] = frame["citations"].notna().astype(int)
    frame["log1p_citations"] = np.log1p(frame["citations"].where(frame["citations"].notna()))
    return frame, dictionary


def write_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(RESULTS / f"{name}.csv", index=False)


def save_figure(
    fig: plt.Figure,
    name: str,
    data: pd.DataFrame,
    description: str,
    interpretation: str,
) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    data.to_csv(FIGURES / f"{name}.csv", index=False)
    metadata = {
        "figure": name,
        "description": description,
        "interpretation": interpretation,
        "source": DATA_PATH.name,
        "rows": int(len(data)),
        "generated_by": "analysis/q12.py",
    }
    (FIGURES / f"{name}.meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plt.close(fig)


def missingness_audit(frame: pd.DataFrame, dictionary: pd.DataFrame) -> None:
    raw_fields = dictionary["Column"].dropna().tolist()
    missing = pd.DataFrame(
        {
            "field": raw_fields,
            "missing_count": [int(frame[c].isna().sum()) for c in raw_fields],
        }
    )
    missing["n_rows"] = len(frame)
    missing["missing_rate"] = missing["missing_count"] / len(frame)
    missing = missing.sort_values(["missing_rate", "field"], ascending=[False, True])
    write_table(missing, "missingness_by_field")

    row_missing = frame[raw_fields].isna().sum(axis=1).value_counts().sort_index()
    row_missing_table = row_missing.rename_axis("missing_fields").reset_index(name="rows")
    row_missing_table["share"] = row_missing_table["rows"] / len(frame)
    write_table(row_missing_table, "missingness_by_row")

    associations = []
    test_fields = raw_fields
    for field in test_fields:
        missing_flag = frame[field].isna().astype(int)
        year_valid = frame["publication_year"].notna()
        if missing_flag.nunique() == 2:
            rho, p_year = spearmanr(
                frame.loc[year_valid, "publication_year"],
                missing_flag.loc[year_valid],
            )
        else:
            rho, p_year = np.nan, np.nan

        org_mask = frame["organization_type"].notna()
        org_table = pd.crosstab(
            frame.loc[org_mask, "organization_type"], missing_flag.loc[org_mask]
        )
        if org_table.shape[0] > 1 and org_table.shape[1] > 1:
            _, p_org, _, _ = chi2_contingency(org_table)
        else:
            p_org = np.nan

        open_mask = frame["openness"].notna()
        open_table = pd.crosstab(
            frame.loc[open_mask, "openness"], missing_flag.loc[open_mask]
        )
        if open_table.shape[0] > 1 and open_table.shape[1] > 1:
            _, p_open, _, _ = chi2_contingency(open_table)
        else:
            p_open = np.nan
        associations.append(
            {
                "field": field,
                "year_spearman_rho": rho,
                "year_p_value": p_year,
                "organization_type_p_value": p_org,
                "openness_p_value": p_open,
                "year_related_p05": bool(pd.notna(p_year) and p_year < 0.05),
                "organization_related_p05": bool(
                    pd.notna(p_org) and p_org < 0.05
                ),
                "openness_related_p05": bool(pd.notna(p_open) and p_open < 0.05),
            }
        )
    write_table(pd.DataFrame(associations), "missingness_association_tests")


def integrity_audit(frame: pd.DataFrame) -> None:
    duplicate_models = frame[frame["model"].duplicated(keep=False)].copy()
    duplicate_models = duplicate_models[
        ["model", "publication_date", "publication_year"]
    ].sort_values("model")
    write_table(duplicate_models, "duplicate_model_keys")

    duplicate_rows = frame[frame.drop(columns=["publication_date_parsed"]).duplicated(keep=False)]
    write_table(duplicate_rows, "duplicate_full_rows")

    date_valid = frame["publication_date_parsed"].between(
        VALID_DATE_MIN, VALID_DATE_MAX, inclusive="both"
    )
    date_audit = pd.DataFrame(
        [
            {
                "n_rows": len(frame),
                "invalid_or_unparsed_dates": int((~date_valid).sum()),
                "year_mismatch": int(
                    (
                        frame["publication_date_parsed"].dt.year
                        != frame["publication_year"]
                    )
                    .fillna(False)
                    .sum()
                ),
                "date_min": frame["publication_date_parsed"].min(),
                "date_max": frame["publication_date_parsed"].max(),
                "duplicate_model_keys": int(frame["model"].duplicated().sum()),
                "duplicate_full_rows": int(
                    frame.drop(columns=["publication_date_parsed"]).duplicated().sum()
                ),
            }
        ]
    )
    write_table(date_audit, "integrity_summary")

    scale_fields = [
        "parameters",
        "training_compute_flop",
        "training_dataset_size",
        "implied_training_tokens",
        "training_compute_cost_2023_usd",
        "citations",
    ]
    outlier_rows = []
    for field in scale_fields:
        values = frame[field].where(frame[field] > 0).dropna()
        if len(values) < 4:
            continue
        logs = np.log10(values)
        q1, q3 = logs.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_indices = logs[(logs < lower) | (logs > upper)].index
        for idx in outlier_indices:
            outlier_rows.append(
                {
                    "field": field,
                    "model": frame.loc[idx, "model"],
                    "publication_year": frame.loc[idx, "publication_year"],
                    "value": frame.loc[idx, field],
                    "log10_value": np.log10(frame.loc[idx, field]),
                    "lower_log10_fence": lower,
                    "upper_log10_fence": upper,
                    "criterion": "1.5 IQR on positive log10 values",
                }
            )
    write_table(pd.DataFrame(outlier_rows), "log_scale_outliers")


def descriptive_statistics(frame: pd.DataFrame) -> None:
    numeric_fields = [
        "publication_year",
        "parameters",
        "training_compute_flop",
        "training_compute_cost_2023_usd",
        "citations",
    ]
    rows = []
    for field in numeric_fields:
        values = frame[field].dropna()
        if field == "citations":
            scale = "log1p"
            transformed = np.log1p(values)
        elif field == "publication_year":
            scale = "raw"
            transformed = values
        else:
            scale = "log10_positive"
            transformed = np.log10(values[values > 0])
        rows.append(
            {
                "variable": field,
                "scale": scale,
                "n": int(len(transformed)),
                "mean": transformed.mean(),
                "median": transformed.median(),
                "q25": transformed.quantile(0.25),
                "q75": transformed.quantile(0.75),
                "skewness": transformed.skew(),
                "raw_min": values.min(),
                "raw_max": values.max(),
            }
        )
    write_table(pd.DataFrame(rows), "descriptive_numeric")

    for field in ["primary_domain_filled", "organization_type_filled", "openness"]:
        counts = (
            frame[field]
            .value_counts(dropna=False)
            .rename_axis(field)
            .reset_index(name="count")
        )
        counts["share"] = counts["count"] / len(frame)
        write_table(counts, f"distribution_{field}")


def make_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    model_frame = frame[frame["citations"].notna()].copy()
    model_frame["log10_parameters_raw"] = np.log10(
        model_frame["parameters"].where(model_frame["parameters"] > 0)
    )
    model_frame["log10_compute_raw"] = np.log10(
        model_frame["training_compute_flop"].where(
            model_frame["training_compute_flop"] > 0
        )
    )
    model_frame["parameters_missing"] = model_frame["log10_parameters_raw"].isna().astype(int)
    model_frame["compute_missing"] = model_frame["log10_compute_raw"].isna().astype(int)
    model_frame["year_centered"] = model_frame["publication_year"] - 2015
    model_frame["is_frontier_numeric"] = model_frame["is_frontier_model"].astype(int)
    model_frame["is_finetune_numeric"] = model_frame["is_finetune"].astype(int)
    model_frame["link_group"] = model_frame["link"].fillna(
        "missing_link:" + model_frame["model"].astype(str)
    )
    return model_frame


def fit_imputation_stats(reference: pd.DataFrame) -> dict[str, object]:
    stats: dict[str, object] = {}
    for raw_field, output_field in [
        ("log10_parameters_raw", "log10_parameters_imputed"),
        ("log10_compute_raw", "log10_compute_imputed"),
    ]:
        group_medians = reference.groupby(
            ["year_post2015", "primary_domain_filled"]
        )[raw_field].median()
        era_medians = reference.groupby("year_post2015")[raw_field].median()
        stats[output_field] = {
            "group_medians": group_medians,
            "era_medians": era_medians,
            "global_median": reference[raw_field].median(),
        }
    return stats


def apply_imputation_stats(
    model_frame: pd.DataFrame, stats: dict[str, object]
) -> pd.DataFrame:
    result = model_frame.copy()
    for raw_field, output_field in [
        ("log10_parameters_raw", "log10_parameters_imputed"),
        ("log10_compute_raw", "log10_compute_imputed"),
    ]:
        field_stats = stats[output_field]
        group_keys = list(
            zip(result["year_post2015"], result["primary_domain_filled"])
        )
        group_medians = pd.Series(
            [
                field_stats["group_medians"].get(key, np.nan)
                for key in group_keys
            ],
            index=result.index,
        )
        era_medians = result["year_post2015"].map(field_stats["era_medians"])
        result[output_field] = (
            result[raw_field]
            .fillna(group_medians)
            .fillna(era_medians)
            .fillna(field_stats["global_median"])
        )
    return result


def build_design(
    model_frame: pd.DataFrame,
    groups: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    group_values = {
        "year": ["year_centered"],
        "parameters": ["log10_parameters_imputed", "parameters_missing"],
        "compute": ["log10_compute_imputed", "compute_missing"],
        "frontier": ["is_frontier_numeric"],
        "finetune": ["is_finetune_numeric"],
    }
    category_fields = {
        "domain": "primary_domain_filled",
        "organization": "organization_type_filled",
        "openness": "openness",
    }
    if groups is None:
        groups = list(group_values) + list(category_fields)
    design = pd.DataFrame(index=model_frame.index)
    term_columns: dict[str, list[str]] = {}
    for group in groups:
        if group in group_values:
            columns = group_values[group]
            design[columns] = model_frame[columns].astype(float)
            term_columns[group] = columns
        elif group in category_fields:
            field = category_fields[group]
            dummies = pd.get_dummies(
                model_frame[field], prefix=field, drop_first=True, dtype=float
            )
            design = pd.concat([design, dummies], axis=1)
            term_columns[group] = dummies.columns.tolist()
    design = sm.add_constant(design, has_constant="add")
    return design.astype(float), term_columns


def fit_ols(model_frame: pd.DataFrame, groups: list[str]) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame, dict[str, list[str]]]:
    design, term_columns = build_design(model_frame, groups)
    result = sm.OLS(model_frame["log1p_citations"], design).fit()
    return result, design, term_columns


def prediction_metrics(
    result: sm.regression.linear_model.RegressionResultsWrapper,
    design: pd.DataFrame,
    y: pd.Series,
    split_name: str,
) -> dict[str, float | str]:
    prediction = result.predict(design)
    return {
        "method": split_name,
        "n": int(len(y)),
        "r2": r2_score(y, prediction),
        "rmse": mean_squared_error(y, prediction) ** 0.5,
        "mae": mean_absolute_error(y, prediction),
    }


def select_by_ic(
    model_frame: pd.DataFrame,
    candidate_groups: list[str],
    criterion: str,
    base_groups: list[str],
) -> tuple[list[str], float, float]:
    selected = list(base_groups)
    remaining = [g for g in candidate_groups if g not in selected]
    current_result, _, _ = fit_ols(model_frame, selected)
    current_score = getattr(current_result, criterion)
    improved = True
    while improved and remaining:
        improved = False
        trials = []
        for group in remaining:
            trial_groups = selected + [group]
            trial_result, _, _ = fit_ols(model_frame, trial_groups)
            trials.append((getattr(trial_result, criterion), group, trial_result))
        trials.sort(key=lambda item: item[0])
        best_score, best_group, best_result = trials[0]
        if best_score + 1e-8 < current_score:
            selected.append(best_group)
            remaining.remove(best_group)
            current_score = best_score
            current_result = best_result
            improved = True
    return selected, float(current_result.aic), float(current_result.bic)


def stepwise_selection(
    model_frame: pd.DataFrame,
    candidate_groups: list[str],
    base_groups: list[str],
) -> tuple[list[str], float, float]:
    selected = list(candidate_groups)
    current_result, _, _ = fit_ols(model_frame, selected)
    current_score = current_result.aic
    improved = True
    while improved:
        improved = False
        trials = []
        for group in selected:
            if group in base_groups:
                continue
            trial_groups = [g for g in selected if g != group]
            trial_result, _, _ = fit_ols(model_frame, trial_groups)
            trials.append((trial_result.aic, group, trial_result))
        if not trials:
            break
        trials.sort(key=lambda item: item[0])
        best_score, removed, best_result = trials[0]
        if best_score + 1e-8 < current_score:
            selected.remove(removed)
            current_score = best_score
            current_result = best_result
            improved = True
    return selected, float(current_result.aic), float(current_result.bic)


def lasso_analysis(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    groups: list[str],
) -> tuple[LassoCV, list[str], dict[str, float]]:
    train_design, _ = build_design(train_frame, groups)
    validation_design, _ = build_design(validation_frame, groups)
    validation_design = validation_design.reindex(
        columns=train_design.columns, fill_value=0.0
    )
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_design.drop(columns=["const"]))
    validation_scaled = scaler.transform(validation_design.drop(columns=["const"]))
    lasso = LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=100000).fit(
        train_scaled, train_frame["log1p_citations"]
    )
    selected = train_design.drop(columns=["const"]).columns[
        np.abs(lasso.coef_) > 1e-8
    ].tolist()
    prediction = lasso.predict(validation_scaled)
    scores = {
        "r2": r2_score(validation_frame["log1p_citations"], prediction),
        "rmse": mean_squared_error(
            validation_frame["log1p_citations"], prediction
        )
        ** 0.5,
        "mae": mean_absolute_error(validation_frame["log1p_citations"], prediction),
        "alpha": float(lasso.alpha_),
    }
    return lasso, selected, scores


def fit_and_diagnose(frame: pd.DataFrame) -> dict[str, object]:
    model_frame = make_model_frame(frame)
    cited_link_counts = model_frame.loc[model_frame["link"].notna(), "link"].value_counts()
    write_table(
        pd.DataFrame(
            [
                {
                    "raw_rows": len(frame),
                    "citation_observed_rows": len(model_frame),
                    "citation_missing_rows": int(frame["citations"].isna().sum()),
                    "zero_citations": int((frame["citations"] == 0).sum()),
                    "post2015_rows": int((frame["publication_year"] > 2015).sum()),
                    "post2015_citation_observed_rows": int(
                        ((frame["publication_year"] > 2015) & frame["citations"].notna()).sum()
                    ),
                    "citation_duplicate_link_groups": int((cited_link_counts > 1).sum()),
                    "citation_duplicate_link_rows": int(cited_link_counts[cited_link_counts > 1].sum()),
                    "citation_duplicate_link_extra_rows": int(
                        (cited_link_counts[cited_link_counts > 1] - 1).sum()
                    ),
                }
            ]
        ),
        "model_sample_summary",
    )

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=RANDOM_STATE
    )
    train_val_pos, test_pos = next(
        splitter.split(model_frame, groups=model_frame["link_group"])
    )
    train_val_idx = model_frame.index[train_val_pos]
    test_idx = model_frame.index[test_pos]
    second_splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=RANDOM_STATE + 1
    )
    train_pos, validation_pos = next(
        second_splitter.split(
            model_frame.loc[train_val_idx],
            groups=model_frame.loc[train_val_idx, "link_group"],
        )
    )
    train_idx = train_val_idx[train_pos]
    validation_idx = train_val_idx[validation_pos]

    split_table = pd.concat(
        [
            pd.DataFrame({"model_index": train_idx, "split": "train"}),
            pd.DataFrame({"model_index": validation_idx, "split": "validation"}),
            pd.DataFrame({"model_index": test_idx, "split": "test"}),
        ],
        ignore_index=True,
    )
    split_table["link_group"] = split_table["model_index"].map(
        model_frame["link_group"]
    )
    write_table(split_table, "grouped_split_assignments")

    imputation_stats = fit_imputation_stats(model_frame.loc[train_idx])
    train = apply_imputation_stats(model_frame.loc[train_idx], imputation_stats)
    validation = apply_imputation_stats(
        model_frame.loc[validation_idx], imputation_stats
    )
    test = apply_imputation_stats(model_frame.loc[test_idx], imputation_stats)

    all_groups = [
        "year",
        "parameters",
        "compute",
        "frontier",
        "finetune",
        "domain",
        "organization",
        "openness",
    ]
    base_groups = ["year"]
    candidate_specs = {
        "full": all_groups,
        "aic_forward": select_by_ic(train, all_groups, "aic", base_groups)[0],
        "bic_forward": select_by_ic(train, all_groups, "bic", base_groups)[0],
        "stepwise_aic": stepwise_selection(train, all_groups, base_groups)[0],
    }
    performance_rows = []
    selection_rows = []
    for name, groups in candidate_specs.items():
        train_result, train_design, _ = fit_ols(train, groups)
        validation_design, _ = build_design(validation, groups)
        validation_design = validation_design.reindex(
            columns=train_design.columns, fill_value=0.0
        )
        prediction = train_result.predict(validation_design)
        performance_rows.append(
            {
                "method": name,
                "split": "validation",
                "n_train": len(train),
                "n_validation": len(validation),
                "n_test": np.nan,
                "train_r2": train_result.rsquared,
                "validation_r2": r2_score(
                    validation["log1p_citations"], prediction
                ),
                "validation_rmse": mean_squared_error(
                    validation["log1p_citations"], prediction
                )
                ** 0.5,
                "validation_mae": mean_absolute_error(
                    validation["log1p_citations"], prediction
                ),
                "test_r2": np.nan,
                "test_rmse": np.nan,
                "test_mae": np.nan,
                "aic_train": train_result.aic,
                "bic_train": train_result.bic,
            }
        )
        selection_rows.append(
            {
                "method": name,
                "selected_terms": "; ".join(groups),
                "n_terms": len(groups),
                "train_aic": train_result.aic,
                "train_bic": train_result.bic,
            }
        )

    _, lasso_selected, lasso_scores = lasso_analysis(
        train, validation, all_groups
    )
    performance_rows.append(
        {
            "method": "lasso_predictive_control",
            "split": "validation",
            "n_train": len(train),
            "n_validation": len(validation),
            "n_test": np.nan,
            "train_r2": np.nan,
            "validation_r2": lasso_scores["r2"],
            "validation_rmse": lasso_scores["rmse"],
            "validation_mae": lasso_scores["mae"],
            "test_r2": np.nan,
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "aic_train": np.nan,
            "bic_train": np.nan,
        }
    )
    selection_rows.append(
        {
            "method": "lasso_predictive_control",
            "selected_terms": "; ".join(lasso_selected),
            "n_terms": len(lasso_selected),
            "train_aic": np.nan,
            "train_bic": np.nan,
        }
    )

    full_train_design, _ = build_design(train, all_groups)
    full_validation_design, _ = build_design(validation, all_groups)
    full_validation_design = full_validation_design.reindex(
        columns=full_train_design.columns, fill_value=0.0
    )
    ablation_rows = []
    for row in performance_rows:
        ablation_rows.append(
            {
                "candidate": row["method"],
                "decision_scope": "feature selection and regularization",
                "n_train": row["n_train"],
                "n_validation": row["n_validation"],
                "validation_r2": row["validation_r2"],
                "validation_rmse": row["validation_rmse"],
                "validation_mae": row["validation_mae"],
                "winner_reason": "",
            }
        )

    transform_specs = {
        "sqrt_citations": (
            np.sqrt(train["citations"]),
            lambda prediction: np.square(np.maximum(prediction, 0)),
        ),
        "raw_citations": (
            train["citations"],
            lambda prediction: np.maximum(prediction, 0),
        ),
    }
    for name, (transformed_y, inverse) in transform_specs.items():
        transformed_result = sm.OLS(transformed_y, full_train_design).fit()
        transformed_prediction = inverse(
            transformed_result.predict(full_validation_design)
        )
        log_prediction = np.log1p(transformed_prediction)
        ablation_rows.append(
            {
                "candidate": name,
                "decision_scope": "outcome transformation",
                "n_train": len(train),
                "n_validation": len(validation),
                "validation_r2": r2_score(
                    validation["log1p_citations"], log_prediction
                ),
                "validation_rmse": mean_squared_error(
                    validation["log1p_citations"], log_prediction
                )
                ** 0.5,
                "validation_mae": mean_absolute_error(
                    validation["log1p_citations"], log_prediction
                ),
                "winner_reason": "",
            }
        )

    for name, sample_train, sample_validation in [
        (
            "complete_case_parameters_compute",
            train[train["parameters_missing"].eq(0) & train["compute_missing"].eq(0)],
            validation[
                validation["parameters_missing"].eq(0)
                & validation["compute_missing"].eq(0)
            ],
        ),
        (
            "positive_citations_only",
            train[train["citations"] > 0],
            validation[validation["citations"] > 0],
        ),
    ]:
        if len(sample_train) <= len(all_groups) + 5 or len(sample_validation) < 5:
            continue
        sample_result, sample_design, _ = fit_ols(sample_train, all_groups)
        sample_validation_design, _ = build_design(sample_validation, all_groups)
        sample_validation_design = sample_validation_design.reindex(
            columns=sample_design.columns, fill_value=0.0
        )
        sample_prediction = sample_result.predict(sample_validation_design)
        ablation_rows.append(
            {
                "candidate": name,
                "decision_scope": "missingness and outcome robustness",
                "n_train": len(sample_train),
                "n_validation": len(sample_validation),
                "validation_r2": r2_score(
                    sample_validation["log1p_citations"], sample_prediction
                ),
                "validation_rmse": mean_squared_error(
                    sample_validation["log1p_citations"], sample_prediction
                )
                ** 0.5,
                "validation_mae": mean_absolute_error(
                    sample_validation["log1p_citations"], sample_prediction
                ),
                "winner_reason": "",
            }
        )

    ablation = pd.DataFrame(ablation_rows)
    ols_ablation = ablation[
        ablation["candidate"].isin(
            ["full", "aic_forward", "bic_forward", "stepwise_aic"]
        )
    ]
    winner_idx = ols_ablation["validation_rmse"].idxmin()
    ablation.loc[winner_idx, "winner_reason"] = (
        "Lowest fixed grouped-validation RMSE among the pre-specified OLS candidates; "
        "retained for inference after independent test evaluation."
    )
    write_table(ablation, "ablation")
    write_table(pd.DataFrame(selection_rows), "variable_selection")

    selected_method = str(ablation.loc[winner_idx, "candidate"])
    selected_groups = candidate_specs[selected_method]
    validation_performance = pd.DataFrame(performance_rows)

    train_val = apply_imputation_stats(
        model_frame.loc[train_val_idx], fit_imputation_stats(model_frame.loc[train_val_idx])
    )
    final_test = apply_imputation_stats(
        model_frame.loc[test_idx], fit_imputation_stats(model_frame.loc[train_val_idx])
    )
    final_result, final_design, final_terms = fit_ols(train_val, selected_groups)
    final_test_design, _ = build_design(final_test, selected_groups)
    final_test_design = final_test_design.reindex(
        columns=final_design.columns, fill_value=0.0
    )
    final_test_prediction = final_result.predict(final_test_design)
    final_test_row = pd.DataFrame(
        [
            {
                "method": selected_method,
                "split": "independent_test_after_refit",
                "n_train": len(train_val),
                "n_validation": np.nan,
                "n_test": len(final_test),
                "train_r2": final_result.rsquared,
                "validation_r2": np.nan,
                "validation_rmse": np.nan,
                "validation_mae": np.nan,
                "test_r2": r2_score(
                    final_test["log1p_citations"], final_test_prediction
                ),
                "test_rmse": mean_squared_error(
                    final_test["log1p_citations"], final_test_prediction
                )
                ** 0.5,
                "test_mae": mean_absolute_error(
                    final_test["log1p_citations"], final_test_prediction
                ),
                "aic_train": final_result.aic,
                "bic_train": final_result.bic,
            }
        ]
    )
    write_table(
        pd.concat([validation_performance, final_test_row], ignore_index=True),
        "model_performance",
    )

    coefficient_table = pd.DataFrame(
        {
            "term": final_result.params.index,
            "coefficient": final_result.params.values,
            "std_error": final_result.bse.values,
            "t_value": final_result.tvalues.values,
            "p_value": final_result.pvalues.values,
            "ci_low": final_result.conf_int()[0].values,
            "ci_high": final_result.conf_int()[1].values,
        }
    )
    write_table(coefficient_table, "regression_coefficients")

    vif_rows = []
    for column in final_design.columns:
        if column == "const":
            continue
        vif_rows.append(
            {
                "term": column,
                "vif": variance_inflation_factor(
                    final_design.values,
                    final_design.columns.get_loc(column),
                ),
            }
        )
    write_table(pd.DataFrame(vif_rows), "vif")

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(
        final_result.resid, final_design
    )
    write_table(
        pd.DataFrame(
            [
                {
                    "lm_statistic": bp_lm,
                    "lm_p_value": bp_lm_p,
                    "f_statistic": bp_f,
                    "f_p_value": bp_f_p,
                    "heteroscedasticity_p05": bool(bp_f_p < 0.05),
                }
            ]
        ),
        "breusch_pagan",
    )

    post = train_val[train_val["publication_year"] > 2015].copy()
    post_result, _, _ = fit_ols(post, selected_groups)
    post_coefficients = pd.DataFrame(
        {
            "term": final_result.params.index,
            "all_sample_coefficient": final_result.params.reindex(
                final_result.params.index
            ).values,
            "post2015_coefficient": post_result.params.reindex(
                final_result.params.index
            ).values,
        }
    )
    post_coefficients["difference_post_minus_all"] = (
        post_coefficients["post2015_coefficient"]
        - post_coefficients["all_sample_coefficient"]
    )
    write_table(post_coefficients, "post2015_coefficient_stability")
    write_table(
        pd.DataFrame(
            [
                {
                    "sample": "train_plus_validation_refit",
                    "n": len(train_val),
                    "r2": final_result.rsquared,
                    "adjusted_r2": final_result.rsquared_adj,
                    "aic": final_result.aic,
                    "bic": final_result.bic,
                },
                {
                    "sample": "post2015_train_plus_validation",
                    "n": len(post),
                    "r2": post_result.rsquared,
                    "adjusted_r2": post_result.rsquared_adj,
                    "aic": post_result.aic,
                    "bic": post_result.bic,
                },
            ]
        ),
        "final_model_summary",
    )

    sensitivity_rows = []
    for sample_name, sample in [
        ("imputed_predictors", train_val),
        (
            "complete_case_parameters_compute",
            train_val[
                train_val["parameters_missing"].eq(0)
                & train_val["compute_missing"].eq(0)
            ],
        ),
        ("positive_citations_only", train_val[train_val["citations"] > 0]),
    ]:
        if len(sample) <= len(selected_groups) + 5:
            continue
        sensitivity_result, _, _ = fit_ols(sample, selected_groups)
        sensitivity_rows.append(
            {
                "sample": sample_name,
                "n": len(sample),
                "r2": sensitivity_result.rsquared,
                "adjusted_r2": sensitivity_result.rsquared_adj,
                "aic": sensitivity_result.aic,
                "bic": sensitivity_result.bic,
                "outcome_transform": "log1p(citations)",
            }
        )
    write_table(pd.DataFrame(sensitivity_rows), "sensitivity_analysis")

    full_refit_result, full_refit_design, _ = fit_ols(train_val, all_groups)
    full_coefficient_table = pd.DataFrame(
        {
            "term": full_refit_result.params.index,
            "coefficient": full_refit_result.params.values,
            "std_error": full_refit_result.bse.values,
            "t_value": full_refit_result.tvalues.values,
            "p_value": full_refit_result.pvalues.values,
            "ci_low": full_refit_result.conf_int()[0].values,
            "ci_high": full_refit_result.conf_int()[1].values,
        }
    )
    write_table(full_coefficient_table, "full_model_coefficients")
    full_vif_rows = []
    for column in full_refit_design.columns:
        if column == "const":
            continue
        full_vif_rows.append(
            {
                "term": column,
                "vif": variance_inflation_factor(
                    full_refit_design.values,
                    full_refit_design.columns.get_loc(column),
                ),
            }
        )
    write_table(pd.DataFrame(full_vif_rows), "full_model_vif")
    full_post_result, _, _ = fit_ols(post, all_groups)
    full_post_coefficients = pd.DataFrame(
        {
            "term": full_refit_result.params.index,
            "all_sample_coefficient": full_refit_result.params.reindex(
                full_refit_result.params.index
            ).values,
            "post2015_coefficient": full_post_result.params.reindex(
                full_refit_result.params.index
            ).values,
        }
    )
    full_post_coefficients["difference_post_minus_all"] = (
        full_post_coefficients["post2015_coefficient"]
        - full_post_coefficients["all_sample_coefficient"]
    )
    write_table(full_post_coefficients, "full_model_post2015_coefficient_stability")

    residual_data = pd.DataFrame(
        {
            "fitted": final_result.fittedvalues,
            "residual": final_result.resid,
            "log1p_citations": train_val["log1p_citations"],
            "is_frontier_model": train_val["is_frontier_model"].astype(int),
        }
    )
    write_table(residual_data, "residual_data")
    return {
        "model_frame": model_frame,
        "final_result": final_result,
        "final_design": final_design,
        "final_terms": final_terms,
        "selected_method": selected_method,
        "selected_groups": selected_groups,
        "lasso_selected": lasso_selected,
        "full_result": final_result,
    }


def make_figures(frame: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")

    missing = (
        frame.isna()
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .rename("missing_rate")
        .reset_index()
        .rename(columns={"index": "field"})
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=missing, x="missing_rate", y="field", color="#386cb0", ax=ax)
    ax.set_xlabel("Missing rate")
    ax.set_ylabel("")
    save_figure(
        fig,
        "fig1_missingness",
        missing,
        "Top twenty fields ranked by missing rate.",
        "Missingness is concentrated in training-system and cost fields.",
    )

    annual = (
        frame.groupby("publication_year")
        .agg(
            model_count=("model", "size"),
            median_log10_parameters=(
                "parameters",
                lambda s: np.log10(s[s > 0].median()),
            ),
            median_log10_training_compute=(
                "training_compute_flop",
                lambda s: np.log10(s[s > 0].median()),
            ),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(annual["publication_year"], annual["model_count"], color="#1b9e77")
    axes[0].set_ylabel("Models")
    axes[0].set_title("Annual record count")
    axes[1].plot(
        annual["publication_year"],
        annual["median_log10_parameters"],
        label="Parameters",
        color="#d95f02",
    )
    axes[1].plot(
        annual["publication_year"],
        annual["median_log10_training_compute"],
        label="Training compute",
        color="#7570b3",
    )
    axes[1].set_ylabel("Annual median, log10 scale")
    axes[1].set_xlabel("Publication year")
    axes[1].legend()
    save_figure(
        fig,
        "fig2_time_trends",
        annual,
        "Annual record count and observed median scale indicators.",
        "The annual record count and reported scale both rise in the modern period, while the plotted scale statistics use log10 of the annual median.",
    )

    domain = frame["primary_domain_filled"].value_counts().head(10).rename_axis("category").reset_index(name="count")
    domain["type"] = "Primary domain"
    organization = frame["organization_type_filled"].value_counts().head(10).rename_axis("category").reset_index(name="count")
    organization["type"] = "Organization type"
    category_data = pd.concat([domain, organization], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    sns.barplot(data=domain, x="count", y="category", color="#66c2a5", ax=axes[0])
    sns.barplot(data=organization, x="count", y="category", color="#fc8d62", ax=axes[1])
    axes[0].set_title("Primary domain")
    axes[1].set_title("Organization type")
    for ax in axes:
        ax.set_xlabel("Models")
        ax.set_ylabel("")
    save_figure(
        fig,
        "fig3_domain_organization",
        category_data,
        "Top ten primary domains and organization-type categories.",
        "Language and vision dominate the included models, and industry-affiliated organizations are most frequent.",
    )

    scatter = frame[
        frame["parameters"].gt(0) & frame["training_compute_flop"].gt(0)
    ].copy()
    scatter["log10_parameters"] = np.log10(scatter["parameters"])
    scatter["log10_training_compute_flop"] = np.log10(scatter["training_compute_flop"])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(
        data=scatter,
        x="log10_parameters",
        y="log10_training_compute_flop",
        hue="openness",
        style="is_frontier_model",
        alpha=0.75,
        ax=ax,
    )
    ax.set_xlabel("log10(parameters)")
    ax.set_ylabel("log10(training compute / FLOP)")
    ax.set_title("Observed model scale")
    save_figure(
        fig,
        "fig4_scale_scatter",
        scatter[
            [
                "model",
                "publication_year",
                "log10_parameters",
                "log10_training_compute_flop",
                "openness",
                "is_frontier_model",
            ]
        ],
        "Models with both positive parameter and training-compute observations.",
        "The scale relationship spans many orders of magnitude and is visibly sparse, supporting log transformation and missingness-aware modeling.",
    )

    citation_data = frame[frame["citations"].notna()].copy()
    citation_data["log1p_citations"] = np.log1p(citation_data["citations"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        data=citation_data,
        x="openness",
        y="log1p_citations",
        order=["Open weights", "Closed weights", "Unknown"],
        color="#8da0cb",
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("log1p(citations)")
    ax.set_title("Citation distribution by openness")
    save_figure(
        fig,
        "fig5_citations_openness",
        citation_data[["model", "openness", "citations", "log1p_citations"]],
        "Observed citation counts grouped by openness classification.",
        "Citation distributions differ across openness groups, but the spread and selection of notable models make citations an incomplete influence measure.",
    )

    residual_data = pd.read_csv(RESULTS / "residual_data.csv")
    ordered_residuals = np.sort(residual_data["residual"].to_numpy())
    normal_quantiles, _ = probplot(
        residual_data["residual"], dist="norm", fit=False
    )
    residual_plot_data = residual_data.copy()
    residual_plot_data["normal_quantile"] = normal_quantiles
    residual_plot_data["ordered_residual"] = ordered_residuals
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].scatter(
        residual_data["fitted"],
        residual_data["residual"],
        alpha=0.45,
        color="#1b9e77",
        edgecolor="none",
    )
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Fitted log1p(citations)")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residual versus fitted")
    axes[1].scatter(
        normal_quantiles,
        ordered_residuals,
        alpha=0.45,
        color="#7570b3",
        edgecolor="none",
    )
    axes[1].set_xlabel("Normal quantiles")
    axes[1].set_ylabel("Ordered residuals")
    axes[1].set_title("Normal Q--Q diagnostic")
    save_figure(
        fig,
        "fig6_residual_diagnostics",
        residual_plot_data,
        "Residual-versus-fitted and normal Q--Q diagnostics for the refitted selected OLS model.",
        "The Breusch--Pagan test does not reject homoscedasticity at the five-percent level, while the Q--Q panel records remaining departures from normal residuals.",
    )


def main() -> None:
    prepare_directories()
    frame, dictionary = load_data()
    missingness_audit(frame, dictionary)
    integrity_audit(frame)
    descriptive_statistics(frame)
    model_outputs = fit_and_diagnose(frame)
    make_figures(frame)
    summary = {
        "rows": len(frame),
        "columns": len(dictionary),
        "date_min": str(frame["publication_date_parsed"].min().date()),
        "date_max": str(frame["publication_date_parsed"].max().date()),
        "unique_models": int(frame["model"].nunique()),
        "frontier_models": int(frame["is_frontier_model"].sum()),
        "citation_observed": int(frame["citations"].notna().sum()),
        "zero_citations": int((frame["citations"] == 0).sum()),
        "selected_method": model_outputs["selected_method"],
        "selected_groups": model_outputs["selected_groups"],
        "lasso_selected_features": model_outputs["lasso_selected"],
        "figure_count": 6,
    }
    (RESULTS / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
