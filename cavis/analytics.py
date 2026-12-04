"""Application-layer telemetry analytics, filtering, reliability, and encounter detection for CAVIS.

All computations operate strictly on telemetry already collected in Python
without fabricating missing sensor measurements or modifying hardware interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cavis.config import DEFAULT_SENSOR_LIMITS, RISK_ORDER


@dataclass(frozen=True)
class StoppingDistanceResult:
    """Stopping-distance calculation from explicitly assumed vehicle kinematics."""

    assumed_speed_kmh: float
    assumed_speed_mps: float
    assumed_decel_mps2: float
    reaction_time_s: float
    reaction_distance_m: float
    braking_distance_m: float
    total_stopping_distance_m: float
    total_stopping_distance_cm: float
    current_distance_cm: Optional[float]
    clearance_margin_cm: Optional[float]
    can_stop_safely: Optional[bool]
    disclaimer: str = (
        "Computed from explicitly assumed vehicle speed, deceleration, and reaction time; "
        "not measured by ESP32 sensors."
    )


@dataclass(frozen=True)
class SensorReliabilityStats:
    """Session sensor reliability, variance, noise, and anomaly metrics."""

    total_attempts: int
    valid_frames: int
    invalid_frames: int
    valid_pct: float
    invalid_pct: float
    distance_mean_cm: Optional[float]
    distance_variance_cm2: Optional[float]
    distance_std_cm: Optional[float]
    distance_min_cm: Optional[float]
    distance_max_cm: Optional[float]
    rolling_noise_std_cm: Optional[float]
    anomaly_count: int
    anomaly_pct: float
    reliability_label: str
    startup_transient_count: int = 0
    settled_distance_std_cm: Optional[float] = None


@dataclass(frozen=True)
class ObstacleEncounter:
    """Summary of a contiguous obstacle encounter detected from distance telemetry."""

    encounter_id: str
    start_time: str
    end_time: str
    duration_s: float
    sample_count: int
    min_distance_cm: float
    peak_closing_speed_cm_s: Optional[float]
    min_ttc_s: Optional[float]
    peak_risk_level: str
    peak_risk_index: float
    status: str


@dataclass(frozen=True)
class HistoricalSummary:
    """Aggregate historical distance, velocity, TTC, and risk statistics."""

    sample_count: int
    avg_distance_cm: Optional[float]
    min_distance_cm: Optional[float]
    max_distance_cm: Optional[float]
    avg_closing_speed_cm_s: Optional[float]
    max_closing_speed_cm_s: Optional[float]
    closing_pct: float
    receding_pct: float
    stationary_pct: float
    min_ttc_s: Optional[float]
    median_ttc_s: Optional[float]
    avg_risk_index: Optional[float]
    max_risk_index: Optional[float]
    risk_level_counts: Dict[str, int] = field(default_factory=dict)


def compute_telemetry_series(
    history_records: Sequence[Dict[str, object]],
    moving_avg_window: int = 5,
    median_window: int = 5,
    spike_jump_cm: float = 35.0,
    spike_z_threshold: float = 2.5,
    min_closing_velocity_cm_s: float = 2.5,
    startup_window_samples: int = 2,
) -> pd.DataFrame:
    """Enrich chronological telemetry records with smoothing, velocity, TTC, and anomaly flags.

    Successive-reading relative velocity is computed from consecutive distance_cm
    values and elapsed timestamps (falling back to nominal sample_interval_s when
    epoch_s timestamps are unavailable or non-increasing). TTC is computed only when
    closing speed meets min_closing_velocity_cm_s to avoid misleading huge values from
    near-zero jitter. Raw measurements are never deleted or replaced.
    """
    if not history_records:
        return pd.DataFrame()

    df = pd.DataFrame(history_records).copy()
    df["sample_idx"] = np.arange(1, len(df) + 1)
    df["distance_cm"] = pd.to_numeric(df["distance_cm"], errors="coerce")

    ma_w = max(1, int(moving_avg_window))
    med_w = max(1, int(median_window))

    # Trailing rolling filters preserve causal real-time behavior without modifying raw distance_cm
    df["distance_ma"] = df["distance_cm"].rolling(window=ma_w, min_periods=1).mean().round(2)
    df["distance_median"] = df["distance_cm"].rolling(window=med_w, min_periods=1).median().round(2)

    # Successive distance delta & elapsed time
    dist_diff = df["distance_cm"].diff()
    if "epoch_s" in df.columns and df["epoch_s"].notna().all():
        dt_series = pd.to_numeric(df["epoch_s"], errors="coerce").diff()
        dt_series = dt_series.where(dt_series > 1e-3, DEFAULT_SENSOR_LIMITS.sample_interval_s)
    else:
        dt_series = pd.Series(DEFAULT_SENSOR_LIMITS.sample_interval_s, index=df.index)

    computed_vel = (dist_diff / dt_series).round(2)
    if "relative_velocity" in df.columns:
        provided_vel = pd.to_numeric(df["relative_velocity"], errors="coerce")
        df["estimated_velocity_cm_s"] = provided_vel.combine_first(computed_vel)
    else:
        df["estimated_velocity_cm_s"] = computed_vel

    df["smoothed_velocity_cm_s"] = (
        df["estimated_velocity_cm_s"].rolling(window=min(ma_w, 3), min_periods=1).mean().round(2)
    )

    # Motion state classification using configurable closing/receding deadband
    vel_deadband = max(0.5, float(min_closing_velocity_cm_s))

    def classify_motion(v: float) -> str:
        if pd.isna(v):
            return "UNKNOWN"
        if v <= -vel_deadband:
            return "CLOSING"
        if v >= vel_deadband:
            return "RECEDING"
        return "STATIONARY"

    df["motion_state"] = df["estimated_velocity_cm_s"].apply(classify_motion)

    # Time-to-Collision only when closing faster than min_closing_velocity_cm_s
    closing_mask = (
        df["distance_cm"].notna()
        & df["estimated_velocity_cm_s"].notna()
        & (df["estimated_velocity_cm_s"] <= -float(min_closing_velocity_cm_s))
    )
    df["time_to_collision_s"] = pd.Series(
        np.where(closing_mask, df["distance_cm"] / df["estimated_velocity_cm_s"].abs(), np.nan),
        index=df.index,
        dtype=float,
    ).round(3)

    if "risk_index" not in df.columns:
        df["risk_index"] = np.nan

    # Residual & transparent startup-transient vs runtime anomaly detection
    residual = df["distance_cm"] - df["distance_median"]
    df["residual_cm"] = residual.round(2)
    rolling_res_std = residual.rolling(window=max(5, med_w * 2), min_periods=3).std().fillna(0.0)
    abs_step = dist_diff.abs().fillna(0.0)
    adaptive_thresh = np.maximum(12.0, spike_z_threshold * rolling_res_std)

    is_startup_transient = pd.Series(False, index=df.index)
    settled_deviation = pd.Series(np.nan, index=df.index)
    sw = max(0, int(startup_window_samples))
    if sw > 0 and len(df) >= sw + 2:
        settled_vals = df["distance_cm"].iloc[sw:].dropna()
        if not settled_vals.empty:
            settled_med = float(settled_vals.median())
            settled_deviation = (df["distance_cm"] - settled_med).abs()
            is_startup_transient = (df["sample_idx"] <= sw) & (settled_deviation >= spike_jump_cm)

    prev_was_startup = is_startup_transient.shift(1, fill_value=False)
    returning_to_settled = prev_was_startup & (settled_deviation < spike_jump_cm)

    is_runtime_spike = (
        (~is_startup_transient)
        & (~returning_to_settled)
        & ((abs_step >= spike_jump_cm) | (residual.abs() > adaptive_thresh))
    )

    df["is_startup_transient"] = is_startup_transient
    df["is_anomaly"] = is_startup_transient | is_runtime_spike
    df["anomaly_type"] = np.where(
        is_startup_transient,
        "STARTUP_TRANSIENT",
        np.where(is_runtime_spike, "MEASUREMENT_SPIKE", "NONE"),
    )

    return df


def calculate_stopping_distance(
    assumed_speed_kmh: float,
    assumed_decel_mps2: float,
    reaction_time_s: float = 0.5,
    current_distance_cm: Optional[float] = None,
) -> StoppingDistanceResult:
    """Calculate theoretical stopping distance from explicitly assumed vehicle parameters."""
    if assumed_speed_kmh < 0:
        raise ValueError("assumed_speed_kmh must be non-negative.")
    if assumed_decel_mps2 <= 0:
        raise ValueError("assumed_decel_mps2 must be strictly positive.")
    if reaction_time_s < 0:
        raise ValueError("reaction_time_s must be non-negative.")

    speed_mps = assumed_speed_kmh / 3.6
    reaction_m = speed_mps * reaction_time_s
    braking_m = (speed_mps ** 2) / (2.0 * assumed_decel_mps2)
    total_m = reaction_m + braking_m
    total_cm = total_m * 100.0

    margin_cm: Optional[float] = None
    safe: Optional[bool] = None
    if current_distance_cm is not None:
        margin_cm = round(float(current_distance_cm) - total_cm, 1)
        safe = margin_cm > 0.0

    return StoppingDistanceResult(
        assumed_speed_kmh=round(assumed_speed_kmh, 2),
        assumed_speed_mps=round(speed_mps, 3),
        assumed_decel_mps2=round(assumed_decel_mps2, 2),
        reaction_time_s=round(reaction_time_s, 2),
        reaction_distance_m=round(reaction_m, 3),
        braking_distance_m=round(braking_m, 3),
        total_stopping_distance_m=round(total_m, 3),
        total_stopping_distance_cm=round(total_cm, 1),
        current_distance_cm=round(float(current_distance_cm), 2) if current_distance_cm is not None else None,
        clearance_margin_cm=margin_cm,
        can_stop_safely=safe,
    )


def compute_sensor_reliability(
    series_df: pd.DataFrame,
    total_attempts: int,
    invalid_frames: int,
) -> SensorReliabilityStats:
    """Compute session reliability, invalid reading percentage, variance, and anomaly stats."""
    valid_frames = max(0, int(total_attempts) - int(invalid_frames))
    if total_attempts > 0:
        valid_pct = round((valid_frames / total_attempts) * 100.0, 2)
        invalid_pct = round((invalid_frames / total_attempts) * 100.0, 2)
    else:
        valid_pct = 0.0
        invalid_pct = 0.0

    if series_df.empty or series_df["distance_cm"].dropna().empty:
        return SensorReliabilityStats(
            total_attempts=int(total_attempts),
            valid_frames=valid_frames,
            invalid_frames=int(invalid_frames),
            valid_pct=valid_pct,
            invalid_pct=invalid_pct,
            distance_mean_cm=None,
            distance_variance_cm2=None,
            distance_std_cm=None,
            distance_min_cm=None,
            distance_max_cm=None,
            rolling_noise_std_cm=None,
            anomaly_count=0,
            anomaly_pct=0.0,
            reliability_label="NO DATA",
        )

    dist = series_df["distance_cm"].dropna()
    n = len(dist)
    mean_cm = round(float(dist.mean()), 2)
    var_cm2 = round(float(dist.var(ddof=1)), 2) if n > 1 else 0.0
    std_cm = round(float(dist.std(ddof=1)), 2) if n > 1 else 0.0
    min_cm = round(float(dist.min()), 2)
    max_cm = round(float(dist.max()), 2)

    if "residual_cm" in series_df.columns and series_df["residual_cm"].dropna().size > 1:
        noise_std = round(float(series_df["residual_cm"].dropna().std(ddof=1)), 2)
    else:
        noise_std = 0.0

    anomaly_count = int(series_df["is_anomaly"].sum()) if "is_anomaly" in series_df.columns else 0
    anomaly_pct = round((anomaly_count / n) * 100.0, 2) if n > 0 else 0.0
    startup_count = (
        int(series_df["is_startup_transient"].sum())
        if "is_startup_transient" in series_df.columns
        else 0
    )
    if "is_startup_transient" in series_df.columns:
        settled_vals = series_df.loc[~series_df["is_startup_transient"], "distance_cm"].dropna()
        settled_std = round(float(settled_vals.std(ddof=1)), 2) if len(settled_vals) > 1 else 0.0
    else:
        settled_std = std_cm

    if invalid_pct <= 5.0 and anomaly_pct <= 10.0:
        rel_label = "GOOD"
    elif invalid_pct <= 20.0 and anomaly_pct <= 25.0:
        rel_label = "DEGRADED"
    else:
        rel_label = "POOR"

    return SensorReliabilityStats(
        total_attempts=int(total_attempts),
        valid_frames=valid_frames,
        invalid_frames=int(invalid_frames),
        valid_pct=valid_pct,
        invalid_pct=invalid_pct,
        distance_mean_cm=mean_cm,
        distance_variance_cm2=var_cm2,
        distance_std_cm=std_cm,
        distance_min_cm=min_cm,
        distance_max_cm=max_cm,
        rolling_noise_std_cm=noise_std,
        anomaly_count=anomaly_count,
        anomaly_pct=anomaly_pct,
        reliability_label=rel_label,
        startup_transient_count=startup_count,
        settled_distance_std_cm=settled_std,
    )


def detect_obstacle_encounters(
    series_df: pd.DataFrame,
    entry_distance_cm: float = 130.0,
    exit_distance_cm: float = 145.0,
    min_samples: int = 1,
) -> List[ObstacleEncounter]:
    """Detect contiguous obstacle encounters using hysteresis thresholds.

    An encounter starts when distance_cm <= entry_distance_cm and closes once
    distance_cm > exit_distance_cm.
    """
    if series_df.empty:
        return []
    if exit_distance_cm < entry_distance_cm:
        raise ValueError("exit_distance_cm must be >= entry_distance_cm.")

    risk_rank = {lbl: idx for idx, lbl in enumerate(RISK_ORDER)}
    encounters: List[ObstacleEncounter] = []
    in_encounter = False
    start_pos = 0

    def build_encounter(sub: pd.DataFrame, idx_num: int, is_active: bool) -> ObstacleEncounter:
        start_ts = str(sub["timestamp"].iloc[0])
        end_ts = str(sub["timestamp"].iloc[-1])
        if "epoch_s" in sub.columns and sub["epoch_s"].notna().all() and len(sub) > 1:
            duration_s = max(0.0, float(sub["epoch_s"].iloc[-1] - sub["epoch_s"].iloc[0]))
        else:
            duration_s = max(0.0, (len(sub) - 1) * DEFAULT_SENSOR_LIMITS.sample_interval_s)

        neg_vel = sub["estimated_velocity_cm_s"].dropna()
        neg_vel = neg_vel[neg_vel < -1e-3]
        peak_close = round(float(neg_vel.abs().max()), 2) if not neg_vel.empty else None

        ttc_vals = sub["time_to_collision_s"].dropna()
        min_ttc = round(float(ttc_vals.min()), 2) if not ttc_vals.empty else None

        peak_risk = max(sub["risk_level"].astype(str).tolist(), key=lambda r: risk_rank.get(r, -1))
        ri_vals = pd.to_numeric(sub["risk_index"], errors="coerce").dropna()
        peak_ri = round(float(ri_vals.max()), 1) if not ri_vals.empty else 0.0

        return ObstacleEncounter(
            encounter_id=f"ENC-{idx_num:03d}",
            start_time=start_ts,
            end_time=end_ts,
            duration_s=round(duration_s, 2),
            sample_count=len(sub),
            min_distance_cm=round(float(sub["distance_cm"].min()), 2),
            peak_closing_speed_cm_s=peak_close,
            min_ttc_s=min_ttc,
            peak_risk_level=peak_risk,
            peak_risk_index=peak_ri,
            status="ACTIVE" if is_active else "CLEARED",
        )

    enc_num = 1
    distances = series_df["distance_cm"].to_numpy(dtype=float)
    for pos, d in enumerate(distances):
        if np.isnan(d):
            continue
        if not in_encounter and d <= entry_distance_cm:
            in_encounter = True
            start_pos = pos
        elif in_encounter and d > exit_distance_cm:
            sub_df = series_df.iloc[start_pos:pos]
            if len(sub_df) >= min_samples:
                encounters.append(build_encounter(sub_df, enc_num, is_active=False))
                enc_num += 1
            in_encounter = False

    if in_encounter:
        sub_df = series_df.iloc[start_pos:]
        if len(sub_df) >= min_samples:
            encounters.append(build_encounter(sub_df, enc_num, is_active=True))

    return encounters


def summarize_historical_analytics(series_df: pd.DataFrame) -> HistoricalSummary:
    """Summarize historical distance, velocity, TTC, and risk across collected samples."""
    if series_df.empty:
        return HistoricalSummary(
            sample_count=0,
            avg_distance_cm=None,
            min_distance_cm=None,
            max_distance_cm=None,
            avg_closing_speed_cm_s=None,
            max_closing_speed_cm_s=None,
            closing_pct=0.0,
            receding_pct=0.0,
            stationary_pct=0.0,
            min_ttc_s=None,
            median_ttc_s=None,
            avg_risk_index=None,
            max_risk_index=None,
            risk_level_counts={lbl: 0 for lbl in RISK_ORDER},
        )

    n = len(series_df)
    dist = series_df["distance_cm"].dropna()
    vel = series_df["estimated_velocity_cm_s"].dropna()
    closing_vel = vel[vel < -2.0]
    motion = series_df["motion_state"]
    known_motion = motion[motion != "UNKNOWN"]
    m_total = max(len(known_motion), 1)

    ttc = series_df["time_to_collision_s"].dropna()
    ri = pd.to_numeric(series_df["risk_index"], errors="coerce").dropna()
    counts = series_df["risk_level"].value_counts().to_dict()

    return HistoricalSummary(
        sample_count=n,
        avg_distance_cm=round(float(dist.mean()), 2) if not dist.empty else None,
        min_distance_cm=round(float(dist.min()), 2) if not dist.empty else None,
        max_distance_cm=round(float(dist.max()), 2) if not dist.empty else None,
        avg_closing_speed_cm_s=round(float(closing_vel.abs().mean()), 2) if not closing_vel.empty else None,
        max_closing_speed_cm_s=round(float(closing_vel.abs().max()), 2) if not closing_vel.empty else None,
        closing_pct=round(float((known_motion == "CLOSING").sum() / m_total) * 100.0, 1),
        receding_pct=round(float((known_motion == "RECEDING").sum() / m_total) * 100.0, 1),
        stationary_pct=round(float((known_motion == "STATIONARY").sum() / m_total) * 100.0, 1),
        min_ttc_s=round(float(ttc.min()), 2) if not ttc.empty else None,
        median_ttc_s=round(float(ttc.median()), 2) if not ttc.empty else None,
        avg_risk_index=round(float(ri.mean()), 1) if not ri.empty else None,
        max_risk_index=round(float(ri.max()), 1) if not ri.empty else None,
        risk_level_counts={lbl: int(counts.get(lbl, 0)) for lbl in RISK_ORDER},
    )
