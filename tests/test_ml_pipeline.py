"""Tests for leakage-free, scenario-grouped ML training and benchmarking."""

from pathlib import Path

import numpy as np

from cavis.config import EXTENDED_ML_FEATURE_COLUMNS
from cavis.dataset import (
    generate_large_synthetic_dataset,
    generate_synthetic_dataset,
    save_synthetic_dataset_parquet,
)
from cavis.ml_pipeline import (
    predict_single_sample,
    run_scaling_benchmark,
    train_and_evaluate_models,
)


def test_ml_pipeline_trains_and_evaluates_both_models():
    df = generate_synthetic_dataset(n_samples=800, seed=42, missing_velocity_rate=0.03)
    res = train_and_evaluate_models(df, test_size=0.25, random_state=42)

    assert res.train_rows == 600
    assert res.test_rows == 200
    assert set(res.models.keys()) == {"Decision Tree", "Random Forest"}
    assert len(res.comparison_df) == 2

    for name, ev in res.models.items():
        assert 0.5 <= ev.accuracy <= 1.0
        assert ev.train_time_s >= 0.0
        assert ev.predict_time_s >= 0.0
        assert ev.confusion_matrix.shape == (4, 4)
        assert ev.confusion_matrix.sum() == 200
        assert np.isclose(ev.feature_importances["importance"].sum(), 1.0, atol=1e-5)

        pred, probs = predict_single_sample(
            ev.pipeline,
            distance_cm=22.0,
            ir_detected=True,
            distance_change=-8.0,
            relative_velocity=None,
        )
        assert pred in res.class_labels
        assert np.isclose(sum(probs.values()), 1.0, atol=1e-3)


def test_scenario_grouped_split_prevents_leakage_and_benchmarks_subsets(tmp_path: Path):
    df = generate_large_synthetic_dataset(n_samples=10_000, seed=42, chunk_size=5_000, missing_rate=0.03)
    res = train_and_evaluate_models(
        df=df,
        test_size=0.20,
        random_state=42,
        feature_columns=EXTENDED_ML_FEATURE_COLUMNS,
        use_group_split=True,
        n_jobs=1,
    )
    assert res.split_strategy.startswith("scenario_grouped")
    assert res.overlap_scenarios == 0
    assert res.unique_train_scenarios is not None and res.unique_test_scenarios is not None
    assert "Train Time (s)" in res.comparison_df.columns
    assert "Predict Time (s)" in res.comparison_df.columns
    assert "F1-Score (Macro)" in res.comparison_df.columns

    pq_path = tmp_path / "bench.parquet"
    save_synthetic_dataset_parquet(pq_path, n_samples=12_000, seed=42, chunk_size=6_000)
    bench_df = run_scaling_benchmark(
        parquet_path=pq_path,
        subset_sizes=[4_000, 8_000],
        feature_columns=EXTENDED_ML_FEATURE_COLUMNS,
        rf_n_estimators=20,
        n_jobs=1,
    )
    assert len(bench_df) == 4
    assert (bench_df["Overlap Scenarios"] == 0).all()
