"""Tests for CAVIS application-layer analytics, filtering, stopping distance, reliability, and encounters."""

import numpy as np
import pytest

from cavis.analytics import (
    calculate_stopping_distance,
    compute_sensor_reliability,
    compute_telemetry_series,
    detect_obstacle_encounters,
    summarize_historical_analytics,
)


def _sample_records():
    # Sequence: far clear -> approaching encounter with 1 spike anomaly -> clearing
    distances = [200.0, 195.0, 120.0, 90.0, 60.0, 145.0, 55.0, 160.0, 180.0]
    risks = ["LOW", "LOW", "MODERATE", "MODERATE", "HIGH", "LOW", "HIGH", "LOW", "LOW"]
    risk_idx = [0.0, 5.0, 32.0, 48.0, 74.0, 10.0, 76.0, 8.0, 4.0]
    recs = []
    for i, (d, r, ri) in enumerate(zip(distances, risks, risk_idx)):
        recs.append(
            {
                "timestamp": f"00:00:{i:02d}.00",
                "epoch_s": 1000.0 + i * 0.5,
                "distance_cm": d,
                "ir_detected": 0,
                "distance_change": 0.0 if i == 0 else d - distances[i - 1],
                "relative_velocity": None,
                "risk_level": r,
                "risk_index": ri,
                "action": "CAUTION" if r in ("MODERATE", "HIGH") else "GO STRAIGHT",
                "is_simulated": False,
                "source": "ESP32 Serial (COM9)",
            }
        )
    return recs


def test_telemetry_series_smoothing_velocity_ttc_and_anomaly():
    df = compute_telemetry_series(_sample_records(), moving_avg_window=3, median_window=3, spike_jump_cm=35.0)
    assert len(df) == 9
    assert "distance_ma" in df.columns
    assert "distance_median" in df.columns
    # Between idx 0 (200.0) and idx 1 (195.0) over 0.5s => -10.0 cm/s closing
    assert df["estimated_velocity_cm_s"].iloc[1] == pytest.approx(-10.0)
    assert df["motion_state"].iloc[1] == "CLOSING"
    assert df["time_to_collision_s"].iloc[1] == pytest.approx(19.5)
    # Between idx 7 (160) and idx 8 (180) over 0.5s => +40.0 cm/s receding, TTC must be NaN
    assert df["estimated_velocity_cm_s"].iloc[8] == pytest.approx(40.0)
    assert df["motion_state"].iloc[8] == "RECEDING"
    assert np.isnan(df["time_to_collision_s"].iloc[8])
    # Spike jumps (>= 35 cm) should be flagged
    assert df["is_anomaly"].sum() >= 1


def test_stopping_distance_calculator_physics_and_validation():
    # 36 km/h = 10 m/s; reaction 0.5s => 5 m; decel 5 m/s^2 => 100/(10) = 10 m; total = 15 m = 1500 cm
    res = calculate_stopping_distance(
        assumed_speed_kmh=36.0,
        assumed_decel_mps2=5.0,
        reaction_time_s=0.5,
        current_distance_cm=1200.0,
    )
    assert res.reaction_distance_m == pytest.approx(5.0)
    assert res.braking_distance_m == pytest.approx(10.0)
    assert res.total_stopping_distance_m == pytest.approx(15.0)
    assert res.total_stopping_distance_cm == pytest.approx(1500.0)
    assert res.clearance_margin_cm == pytest.approx(-300.0)
    assert res.can_stop_safely is False

    with pytest.raises(ValueError):
        calculate_stopping_distance(assumed_speed_kmh=20.0, assumed_decel_mps2=0.0)


def test_sensor_reliability_encounters_and_historical_summary():
    df = compute_telemetry_series(_sample_records(), moving_avg_window=3, median_window=3)
    rel = compute_sensor_reliability(df, total_attempts=10, invalid_frames=1)
    assert rel.valid_frames == 9
    assert rel.invalid_frames == 1
    assert rel.invalid_pct == pytest.approx(10.0)
    assert rel.distance_variance_cm2 is not None and rel.distance_variance_cm2 > 0

    encounters = detect_obstacle_encounters(df, entry_distance_cm=130.0, exit_distance_cm=140.0)
    assert len(encounters) == 2
    assert encounters[0].encounter_id == "ENC-001"
    assert encounters[0].min_distance_cm == pytest.approx(60.0)
    assert encounters[0].status == "CLEARED"
    assert encounters[1].min_distance_cm == pytest.approx(55.0)

    hist = summarize_historical_analytics(df)
    assert hist.sample_count == 9
    assert hist.min_distance_cm == pytest.approx(55.0)
    assert hist.max_risk_index == pytest.approx(76.0)
    assert hist.risk_level_counts["HIGH"] == 2


def test_startup_spike_preserved_and_near_zero_ttc_suppressed():
    # Initial 250 cm spike followed by stable ~30 cm readings with slight +/-0.5 cm/s jitter
    distances = [250.0, 30.2, 30.0, 29.8, 30.1, 30.0, 29.9]
    recs = []
    for i, d in enumerate(distances):
        recs.append(
            {
                "timestamp": f"00:00:{i:02d}",
                "timestamp_iso": f"2026-12-04T00:00:{i:02d}+00:00",
                "epoch_s": 2000.0 + i * 0.5,
                "distance_cm": d,
                "ir_detected": 0,
                "distance_change": 0.0 if i == 0 else d - distances[i - 1],
                "relative_velocity": None,
                "risk_level": "HIGH" if d <= 65.0 else "LOW",
                "risk_index": 41.0 if d <= 65.0 else 0.0,
                "action": "CAUTION" if d <= 65.0 else "GO STRAIGHT",
                "is_simulated": False,
                "source": "ESP32 Serial (COM9)",
            }
        )

    df = compute_telemetry_series(
        recs,
        moving_avg_window=5,
        median_window=5,
        spike_jump_cm=35.0,
        min_closing_velocity_cm_s=2.5,
        startup_window_samples=2,
    )
    # Raw initial spike must NEVER be deleted or overwritten
    assert df["distance_cm"].iloc[0] == 250.0
    assert bool(df["is_startup_transient"].iloc[0]) is True
    assert df["anomaly_type"].iloc[0] == "STARTUP_TRANSIENT"
    # Returning to settled ~30 cm at idx 1 must NOT be falsely flagged as an anomaly
    assert bool(df["is_anomaly"].iloc[1]) is False
    # Median filter settles cleanly at ~30.0 cm once stable samples accumulate
    assert df["distance_median"].iloc[-1] == pytest.approx(30.0, abs=0.2)
    # Near-zero jitter (-0.4 cm/s at idx 2,3,6) must yield NaN TTC rather than huge finite TTC
    assert df["time_to_collision_s"].iloc[2:].isna().all()

    rel = compute_sensor_reliability(df, total_attempts=7, invalid_frames=0)
    assert rel.startup_transient_count == 1
    assert rel.settled_distance_std_cm is not None and rel.settled_distance_std_cm < 0.2
