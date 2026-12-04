"""Tests for backward-compatible and large-scale synthetic dataset generation."""

from pathlib import Path

import numpy as np
import pandas as pd

from cavis.config import (
    DEFAULT_SENSOR_LIMITS,
    FEATURE_COLUMNS,
    LARGE_DATASET_COLUMNS,
    RISK_ORDER,
    TARGET_COLUMN,
    VehicleAction,
)
from cavis.dataset import (
    OBSTACLE_TYPES,
    SCENARIO_TYPES,
    export_parquet_to_csv,
    generate_large_synthetic_dataset,
    generate_synthetic_chunks,
    generate_synthetic_dataset,
    get_class_distribution,
    get_correlation_matrix,
    get_dataset_dimensions,
    get_missing_value_report,
    get_statistical_summary,
    load_or_compute_parquet_metadata,
    read_parquet_page,
    sample_parquet_dataset,
    sample_scenario_grouped_subset,
    save_synthetic_dataset_parquet,
)


def test_synthetic_dataset_schema_and_reproducibility():
    df1 = generate_synthetic_dataset(n_samples=600, seed=123, missing_velocity_rate=0.05)
    df2 = generate_synthetic_dataset(n_samples=600, seed=123, missing_velocity_rate=0.05)
    pd.testing.assert_frame_equal(df1, df2)

    assert list(df1.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert len(df1) == 600
    assert set(df1[TARGET_COLUMN].unique()).issubset(set(RISK_ORDER))
    assert df1["relative_velocity"].isna().sum() > 0


def test_exploration_helpers_return_expected_structures():
    df = generate_synthetic_dataset(n_samples=400, seed=42, missing_velocity_rate=0.02)
    dims = get_dataset_dimensions(df)
    assert dims["rows"] == 400
    assert dims["columns"] == 5

    miss = get_missing_value_report(df)
    assert set(miss["column"]) == set(df.columns)

    stats = get_statistical_summary(df)
    assert "mean" in stats.columns

    cls_dist = get_class_distribution(df)
    assert list(cls_dist["risk_level"]) == RISK_ORDER
    assert cls_dist["count"].sum() == 400

    corr = get_correlation_matrix(df)
    assert corr.shape == (5, 5)


def test_large_scale_chunk_consistency_and_feature_validation():
    chunks_a = list(generate_synthetic_chunks(n_samples=12_000, seed=77, chunk_size=3_000))
    chunks_b = list(generate_synthetic_chunks(n_samples=12_000, seed=77, chunk_size=5_000))

    assert [len(c) for c in chunks_a] == [3_000, 3_000, 3_000, 3_000]
    assert [len(c) for c in chunks_b] == [5_000, 5_000, 2_000]

    df_a = pd.concat(chunks_a, ignore_index=True)
    df_b = pd.concat(chunks_b, ignore_index=True)
    pd.testing.assert_frame_equal(df_a, df_b)

    assert list(df_a.columns) == LARGE_DATASET_COLUMNS
    assert set(df_a["scenario_type"].unique()) == set(SCENARIO_TYPES)
    assert set(df_a["obstacle_type"].unique()).issubset(set(OBSTACLE_TYPES))
    assert set(df_a["risk_level"].unique()).issubset(set(RISK_ORDER))
    valid_actions = {
        VehicleAction.GO_STRAIGHT.value,
        VehicleAction.CAUTION.value,
        VehicleAction.STOP.value,
    }
    assert set(df_a["recommended_action"].unique()).issubset(valid_actions)

    # Physical bounds on non-null ultrasonic distance
    valid_d = df_a["distance_cm"].dropna()
    assert (valid_d >= DEFAULT_SENSOR_LIMITS.min_distance_cm).all()
    assert (valid_d <= DEFAULT_SENSOR_LIMITS.max_distance_cm).all()

    # TTC must be null whenever relative_velocity >= 0 or distance/velocity is null
    non_closing = df_a["relative_velocity"].isna() | (df_a["relative_velocity"] >= 0) | df_a["distance_cm"].isna()
    assert df_a.loc[non_closing, "time_to_collision_s"].isna().all()
    closing = (~non_closing) & df_a["time_to_collision_s"].notna()
    assert (df_a.loc[closing, "time_to_collision_s"] > 0).all()


def test_parquet_write_read_pagination_sampling_and_csv_export(tmp_path: Path):
    pq_path = tmp_path / "test_cavis.parquet"
    meta_path = tmp_path / "test_cavis_metadata.json"

    meta = save_synthetic_dataset_parquet(
        output_path=pq_path,
        n_samples=12_000,
        seed=42,
        chunk_size=4_000,
        missing_rate=0.03,
        metadata_path=meta_path,
    )
    assert pq_path.exists()
    assert meta_path.exists()
    assert meta.total_rows == 12_000
    assert meta.num_columns == len(LARGE_DATASET_COLUMNS)
    assert sum(item["count"] for item in meta.class_distribution) == 12_000

    # Recompute metadata without sidecar to confirm row-group streaming matches
    meta_path.unlink()
    recomputed = load_or_compute_parquet_metadata(pq_path, meta_path)
    assert recomputed.total_rows == 12_000
    assert recomputed.missing_counts == meta.missing_counts

    # Paginated reading + filtering
    page_df, total_matched = read_parquet_page(pq_path, page=2, page_size=50)
    assert len(page_df) == 50
    assert total_matched == 12_000

    crit_page, crit_total = read_parquet_page(pq_path, page=1, page_size=20, risk_filter=["CRITICAL"])
    assert len(crit_page) <= 20
    assert (crit_page["risk_level"] == "CRITICAL").all()
    assert crit_total > 0

    # Uniform sampling and scenario-grouped subset sampling
    sampled = sample_parquet_dataset(pq_path, sample_size=1_500, seed=42)
    assert len(sampled) == 1_500

    grouped_sub = sample_scenario_grouped_subset(pq_path, target_rows=3_000, seed=42)
    assert len(grouped_sub) >= 2_500
    # Verify whole scenarios were preserved relative to full dataset
    full_df = generate_large_synthetic_dataset(n_samples=12_000, seed=42, chunk_size=4_000, missing_rate=0.03)
    chosen_scn = grouped_sub["scenario_id"].iloc[0]
    assert len(grouped_sub[grouped_sub["scenario_id"] == chosen_scn]) == len(
        full_df[full_df["scenario_id"] == chosen_scn]
    )

    # CSV export
    csv_out = export_parquet_to_csv(pq_path, tmp_path / "export.csv", max_rows=500)
    assert len(pd.read_csv(csv_out)) == 500
