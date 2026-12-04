"""Reproducible, leakage-free ML training and evaluation pipeline for CAVIS."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from cavis.config import (
    EXTENDED_ML_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    RISK_ORDER,
    TARGET_COLUMN,
    TRAINING_SUBSET_SIZES,
)
from cavis.dataset import sample_scenario_grouped_subset


@dataclass
class ModelEvaluation:
    """Evaluation artifacts for a single trained classifier pipeline."""

    model_name: str
    pipeline: Pipeline
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    f1_macro: float
    classification_report_dict: Dict[str, object]
    classification_report_text: str
    confusion_matrix: np.ndarray
    feature_importances: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    train_time_s: float = 0.0
    predict_time_s: float = 0.0
    predict_latency_ms_per_1k: float = 0.0


@dataclass
class ExperimentResults:
    """Full ML experiment output comparing Decision Tree and Random Forest."""

    dataset_rows: int
    train_rows: int
    test_rows: int
    test_size: float
    random_state: int
    class_labels: List[str]
    models: Dict[str, ModelEvaluation]
    comparison_df: pd.DataFrame
    feature_columns: List[str]
    split_strategy: str = "stratified"
    unique_train_scenarios: Optional[int] = None
    unique_test_scenarios: Optional[int] = None
    overlap_scenarios: int = 0


def build_model_pipelines(
    random_state: int = 42,
    dt_max_depth: int = 6,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 8,
    n_jobs: int = -1,
) -> Dict[str, Pipeline]:
    """Create scikit-learn Pipelines with train-only imputation to prevent leakage."""
    return {
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=dt_max_depth,
                        min_samples_leaf=5,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth,
                        min_samples_leaf=4,
                        random_state=random_state,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        ),
    }


def _split_dataset(
    df: pd.DataFrame,
    feature_cols: List[str],
    test_size: float,
    random_state: int,
    use_group_split: bool,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    str,
    Optional[int],
    Optional[int],
    int,
]:
    """Split dataset using scenario-grouped validation when scenario_id is available."""
    X = df[feature_cols].astype(np.float32)
    y = df[TARGET_COLUMN].astype(str)

    if use_group_split and "scenario_id" in df.columns and df["scenario_id"].nunique() >= 4:
        groups = df["scenario_id"]
        n_splits = max(2, min(10, int(round(1.0 / test_size))))
        unique_groups = int(groups.nunique())

        if unique_groups >= n_splits:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(X, y, groups=groups))
            strategy = f"scenario_grouped_stratified ({n_splits}-fold)"
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_idx, test_idx = next(gss.split(X, y, groups=groups))
            strategy = "scenario_grouped_shuffle"

        train_scns = set(groups.iloc[train_idx].unique())
        test_scns = set(groups.iloc[test_idx].unique())
        overlap = len(train_scns.intersection(test_scns))

        return (
            X.iloc[train_idx].reset_index(drop=True),
            X.iloc[test_idx].reset_index(drop=True),
            y.iloc[train_idx].reset_index(drop=True),
            y.iloc[test_idx].reset_index(drop=True),
            strategy,
            len(train_scns),
            len(test_scns),
            overlap,
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        "stratified_random",
        None,
        None,
        0,
    )


def train_and_evaluate_models(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    dt_max_depth: int = 6,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 8,
    feature_columns: Optional[List[str]] = None,
    use_group_split: bool = True,
    n_jobs: int = -1,
) -> ExperimentResults:
    """Split data cleanly and train/evaluate Decision Tree and Random Forest models.

    When 'scenario_id' is present and use_group_split=True, performs scenario-grouped
    splitting so correlated observations from the same temporal sequence never span
    both training and test sets. Preprocessing (median imputation) is fitted strictly
    on X_train inside each sklearn Pipeline.
    """
    active_features = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    missing_cols = [c for c in active_features + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        split_strategy,
        n_train_scn,
        n_test_scn,
        overlap_scn,
    ) = _split_dataset(
        df=df,
        feature_cols=active_features,
        test_size=test_size,
        random_state=random_state,
        use_group_split=use_group_split,
    )

    pipelines = build_model_pipelines(
        random_state=random_state,
        dt_max_depth=dt_max_depth,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
        n_jobs=n_jobs,
    )

    evaluations: Dict[str, ModelEvaluation] = {}
    comparison_rows = []

    for model_name, pipeline in pipelines.items():
        t_fit_0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t_fit_0

        t_pred_0 = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        predict_time_s = time.perf_counter() - t_pred_0

        n_test = max(len(X_test), 1)
        latency_ms_1k = (predict_time_s / n_test) * 1000.0 * 1000.0

        acc = float(accuracy_score(y_test, y_pred))
        prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        report_dict = classification_report(
            y_test,
            y_pred,
            labels=RISK_ORDER,
            output_dict=True,
            zero_division=0,
        )
        report_text = classification_report(
            y_test,
            y_pred,
            labels=RISK_ORDER,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred, labels=RISK_ORDER)

        clf = pipeline.named_steps["classifier"]
        importances = pd.DataFrame(
            {
                "feature": active_features,
                "importance": clf.feature_importances_,
            }
        ).sort_values(by="importance", ascending=False).reset_index(drop=True)

        evaluations[model_name] = ModelEvaluation(
            model_name=model_name,
            pipeline=pipeline,
            accuracy=acc,
            precision_weighted=prec_w,
            recall_weighted=rec_w,
            f1_weighted=f1_w,
            f1_macro=f1_m,
            classification_report_dict=report_dict,
            classification_report_text=report_text,
            confusion_matrix=cm,
            feature_importances=importances,
            y_test=y_test,
            y_pred=y_pred,
            train_time_s=round(train_time_s, 4),
            predict_time_s=round(predict_time_s, 4),
            predict_latency_ms_per_1k=round(latency_ms_1k, 3),
        )

        comparison_rows.append(
            {
                "Model": model_name,
                "Train Time (s)": round(train_time_s, 4),
                "Predict Time (s)": round(predict_time_s, 4),
                "Latency (ms/1k)": round(latency_ms_1k, 3),
                "Accuracy": round(acc, 4),
                "Precision (Weighted)": round(prec_w, 4),
                "Recall (Weighted)": round(rec_w, 4),
                "F1-Score (Weighted)": round(f1_w, 4),
                "F1-Score (Macro)": round(f1_m, 4),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)

    return ExperimentResults(
        dataset_rows=len(df),
        train_rows=len(X_train),
        test_rows=len(X_test),
        test_size=test_size,
        random_state=random_state,
        class_labels=RISK_ORDER,
        models=evaluations,
        comparison_df=comparison_df,
        feature_columns=active_features,
        split_strategy=split_strategy,
        unique_train_scenarios=n_train_scn,
        unique_test_scenarios=n_test_scn,
        overlap_scenarios=overlap_scn,
    )


def run_scaling_benchmark(
    parquet_path: Path,
    subset_sizes: Sequence[int] = TRAINING_SUBSET_SIZES,
    feature_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    dt_max_depth: int = 6,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 8,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Benchmark Decision Tree and Random Forest across configurable scenario-grouped subsets."""
    active_features = list(feature_columns) if feature_columns is not None else list(EXTENDED_ML_FEATURE_COLUMNS)
    needed_cols = list(dict.fromkeys(["scenario_id"] + active_features + [TARGET_COLUMN]))

    rows = []
    for target_size in subset_sizes:
        sub_df = sample_scenario_grouped_subset(
            parquet_path=parquet_path,
            target_rows=int(target_size),
            seed=random_state,
            columns=needed_cols,
        )
        res = train_and_evaluate_models(
            df=sub_df,
            test_size=test_size,
            random_state=random_state,
            dt_max_depth=dt_max_depth,
            rf_n_estimators=rf_n_estimators,
            rf_max_depth=rf_max_depth,
            feature_columns=active_features,
            use_group_split=True,
            n_jobs=n_jobs,
        )
        for model_name, ev in res.models.items():
            rows.append(
                {
                    "Target Subset": int(target_size),
                    "Actual Rows": res.dataset_rows,
                    "Train Rows": res.train_rows,
                    "Test Rows": res.test_rows,
                    "Split Strategy": res.split_strategy,
                    "Overlap Scenarios": res.overlap_scenarios,
                    "Model": model_name,
                    "Train Time (s)": ev.train_time_s,
                    "Predict Time (s)": ev.predict_time_s,
                    "Latency (ms/1k)": ev.predict_latency_ms_per_1k,
                    "Accuracy": round(ev.accuracy, 4),
                    "Precision (Weighted)": round(ev.precision_weighted, 4),
                    "Recall (Weighted)": round(ev.recall_weighted, 4),
                    "F1-Score (Weighted)": round(ev.f1_weighted, 4),
                    "F1-Score (Macro)": round(ev.f1_macro, 4),
                }
            )
        del sub_df, res
        gc.collect()

    return pd.DataFrame(rows)


def predict_single_sample(
    pipeline: Pipeline,
    distance_cm: float,
    ir_detected: bool,
    distance_change: float,
    relative_velocity: Optional[float],
    feature_columns: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, float]]:
    """Run single-frame inference with an already-fitted CAVIS ML pipeline."""
    cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)
    ttc = (
        float(distance_cm / abs(relative_velocity))
        if (relative_velocity is not None and relative_velocity < -1e-3)
        else np.nan
    )
    values = {
        "distance_cm": float(distance_cm),
        "ir_detected": float(int(ir_detected)),
        "distance_change": float(distance_change),
        "relative_velocity": np.nan if relative_velocity is None else float(relative_velocity),
        "time_to_collision_s": ttc,
        "sensor_noise": 0.0,
    }
    sample = pd.DataFrame([{c: values[c] for c in cols}])
    pred = str(pipeline.predict(sample)[0])
    probs: Dict[str, float] = {}
    if hasattr(pipeline, "predict_proba"):
        raw_probs = pipeline.predict_proba(sample)[0]
        classes = list(pipeline.classes_)
        probs = {str(c): round(float(p), 4) for c, p in zip(classes, raw_probs)}
    return pred, probs
