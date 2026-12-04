"""Configuration, enumerations, and tunable thresholds for CAVIS."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List


class RiskLevel(str, Enum):
    """Collision risk levels ordered from lowest to highest severity."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


RISK_ORDER: List[str] = [
    RiskLevel.LOW.value,
    RiskLevel.MODERATE.value,
    RiskLevel.HIGH.value,
    RiskLevel.CRITICAL.value,
]

RISK_COLORS: Dict[str, str] = {
    RiskLevel.LOW.value: "#10B981",       # Emerald nominal
    RiskLevel.MODERATE.value: "#F59E0B",  # Amber caution
    RiskLevel.HIGH.value: "#F97316",      # Orange warning
    RiskLevel.CRITICAL.value: "#EF4444",  # Red critical
}


class VehicleAction(str, Enum):
    """Recommended vehicle control actions."""

    GO_STRAIGHT = "GO STRAIGHT"
    CAUTION = "CAUTION"
    STOP = "STOP"
    # Directional actions remain simulated unless dedicated lateral sensors exist.
    GO_LEFT = "GO LEFT"
    GO_RIGHT = "GO RIGHT"


class OperatingMode(str, Enum):
    """System operating modes."""

    SIMULATION = "SIMULATION"
    HARDWARE_SERIAL = "HARDWARE_SERIAL"
    HARDWARE_WIFI = "HARDWARE_WIFI"


@dataclass(frozen=True)
class SensorLimits:
    """Physical bounds of the HC-SR04 ultrasonic and IR obstacle sensors."""

    min_distance_cm: float = 2.0
    max_distance_cm: float = 400.0
    ir_effective_range_cm: float = 30.0
    sample_interval_s: float = 0.25


@dataclass
class DecisionThresholds:
    """Configurable thresholds for the explainable collision decision engine.

    Attributes:
        critical_distance_cm: Distance at or below which collision risk is CRITICAL.
        high_distance_cm: Distance at or below which risk is at least HIGH.
        moderate_distance_cm: Distance at or below which risk is at least MODERATE.
        rapid_approach_delta_cm: Negative distance change per step considered rapid closing.
        closing_velocity_high_cm_s: Closing speed (negative relative_velocity) escalating to HIGH.
        closing_velocity_critical_cm_s: Closing speed escalating to CRITICAL when near.
        critical_ttc_s: Time-to-collision threshold (seconds) for CRITICAL escalation.
        high_ttc_s: Time-to-collision threshold (seconds) for HIGH escalation.
        ir_critical_distance_cm: Distance below which an active IR detection triggers CRITICAL.
        min_closing_velocity_for_ttc_cm_s: Minimum closing speed magnitude (cm/s)
            required before computing a finite Time-To-Collision; suppresses noisy
            near-zero jitter from producing misleadingly large TTC values.
    """

    critical_distance_cm: float = 25.0
    high_distance_cm: float = 65.0
    moderate_distance_cm: float = 130.0
    rapid_approach_delta_cm: float = -12.0
    closing_velocity_high_cm_s: float = 60.0
    closing_velocity_critical_cm_s: float = 120.0
    critical_ttc_s: float = 1.0
    high_ttc_s: float = 2.2
    ir_critical_distance_cm: float = 30.0
    min_closing_velocity_for_ttc_cm_s: float = 2.5

    def validate(self) -> None:
        """Validate monotonic ordering and physical sanity of thresholds."""
        if not (0 < self.critical_distance_cm < self.high_distance_cm < self.moderate_distance_cm):
            raise ValueError(
                "Thresholds must satisfy 0 < critical_distance_cm < high_distance_cm < moderate_distance_cm."
            )
        if self.rapid_approach_delta_cm >= 0:
            raise ValueError("rapid_approach_delta_cm must be negative (representing closing distance).")
        if self.closing_velocity_high_cm_s <= 0 or self.closing_velocity_critical_cm_s <= 0:
            raise ValueError("Closing velocity thresholds must be positive magnitudes (cm/s).")
        if not (0 < self.critical_ttc_s < self.high_ttc_s):
            raise ValueError("Time-to-collision thresholds must satisfy 0 < critical_ttc_s < high_ttc_s.")
        if self.ir_critical_distance_cm <= 0:
            raise ValueError("ir_critical_distance_cm must be positive.")
        if self.min_closing_velocity_for_ttc_cm_s <= 0:
            raise ValueError("min_closing_velocity_for_ttc_cm_s must be positive.")


DEFAULT_THRESHOLDS = DecisionThresholds()
DEFAULT_SENSOR_LIMITS = SensorLimits()

# Backward-compatible core live telemetry features
FEATURE_COLUMNS: List[str] = [
    "distance_cm",
    "ir_detected",
    "distance_change",
    "relative_velocity",
]

# Extended numeric sensor features available in large-scale synthetic datasets
EXTENDED_ML_FEATURE_COLUMNS: List[str] = [
    "distance_cm",
    "ir_detected",
    "distance_change",
    "relative_velocity",
    "time_to_collision_s",
    "sensor_noise",
]

LARGE_DATASET_COLUMNS: List[str] = [
    "timestamp",
    "scenario_id",
    "scenario_type",
    "obstacle_type",
    "distance_cm",
    "ir_detected",
    "distance_change",
    "relative_velocity",
    "time_to_collision_s",
    "sensor_noise",
    "risk_level",
    "recommended_action",
]

TARGET_COLUMN: str = "risk_level"

# Large-scale dataset generation defaults and limits
DEFAULT_LARGE_DATASET_ROWS: int = 2_000_000
MAX_LARGE_DATASET_ROWS: int = 5_000_000
DEFAULT_CHUNK_SIZE: int = 100_000
TRAINING_SUBSET_SIZES: List[int] = [10_000, 50_000, 100_000, 250_000, 500_000]

DEFAULT_PARQUET_PATH: Path = Path("data/cavis_synthetic_2m.parquet")
DEFAULT_METADATA_PATH: Path = Path("data/cavis_synthetic_2m_metadata.json")
