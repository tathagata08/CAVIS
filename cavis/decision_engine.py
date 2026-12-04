"""Explainable rule-based collision decision engine for CAVIS."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from cavis.config import DEFAULT_THRESHOLDS, DecisionThresholds, RiskLevel, VehicleAction


RISK_PRIORITY = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


@dataclass(frozen=True)
class DecisionResult:
    """Output of the collision decision engine with explainability metadata."""

    risk_level: RiskLevel
    action: VehicleAction
    baseline_action: VehicleAction
    is_directional_simulated: bool
    time_to_collision_s: Optional[float]
    reasons: List[str] = field(default_factory=list)
    risk_index: float = 0.0
    risk_factors: Dict[str, float] = field(default_factory=dict)
    ttc_status: str = "N/A"
    action_rationale: str = ""


def compute_collision_risk_index(
    distance_cm: float,
    ir_detected: bool,
    relative_velocity: Optional[float],
    ttc_s: Optional[float],
    thresholds: DecisionThresholds,
    ir_available: bool = True,
) -> tuple[float, Dict[str, float]]:
    """Compute a deterministic 0-100 Collision Risk Index and factor breakdown.

    Factors (additive, bounded to [0, 100]):
        - Proximity (0-45): Distance relative to critical/high/moderate zones.
        - Closing Velocity (0-25): Magnitude of negative relative_velocity.
        - TTC Urgency (0-20): Time-to-collision proximity to critical/high TTC limits.
        - IR Confirmation (0-10): Near-field IR trigger when IR sensor is available.
    """
    # 1. Proximity score (0 - 45)
    far_bound = thresholds.moderate_distance_cm * 1.6
    if distance_cm <= thresholds.critical_distance_cm:
        prox_score = 45.0
    elif distance_cm <= thresholds.high_distance_cm:
        span = thresholds.high_distance_cm - thresholds.critical_distance_cm
        prox_score = 30.0 + 15.0 * ((thresholds.high_distance_cm - distance_cm) / span)
    elif distance_cm <= thresholds.moderate_distance_cm:
        span = thresholds.moderate_distance_cm - thresholds.high_distance_cm
        prox_score = 12.0 + 18.0 * ((thresholds.moderate_distance_cm - distance_cm) / span)
    elif distance_cm < far_bound:
        span = far_bound - thresholds.moderate_distance_cm
        prox_score = 12.0 * ((far_bound - distance_cm) / span)
    else:
        prox_score = 0.0

    # 2. Closing velocity score (0 - 25); ignore near-zero jitter below min closing velocity
    if (
        relative_velocity is not None
        and math.isfinite(relative_velocity)
        and relative_velocity <= -thresholds.min_closing_velocity_for_ttc_cm_s
    ):
        closing_speed = abs(relative_velocity)
        vel_score = min(25.0, 25.0 * (closing_speed / thresholds.closing_velocity_critical_cm_s))
    else:
        vel_score = 0.0

    # 3. TTC urgency score (0 - 20)
    if ttc_s is not None and ttc_s >= 0:
        ttc_far = thresholds.high_ttc_s * 2.5
        if ttc_s <= thresholds.critical_ttc_s:
            ttc_score = 20.0
        elif ttc_s <= thresholds.high_ttc_s:
            span = thresholds.high_ttc_s - thresholds.critical_ttc_s
            ttc_score = 10.0 + 10.0 * ((thresholds.high_ttc_s - ttc_s) / span)
        elif ttc_s < ttc_far:
            span = ttc_far - thresholds.high_ttc_s
            ttc_score = 10.0 * ((ttc_far - ttc_s) / span)
        else:
            ttc_score = 0.0
    else:
        ttc_score = 0.0

    # 4. IR confirmation score (0 - 10), strictly 0 when IR is unavailable
    ir_score = 10.0 if (ir_available and ir_detected) else 0.0

    factors = {
        "Proximity": round(prox_score, 1),
        "Closing Velocity": round(vel_score, 1),
        "TTC Urgency": round(ttc_score, 1),
        "IR Confirmation": round(ir_score, 1),
    }
    total_index = round(min(100.0, max(0.0, sum(factors.values()))), 1)
    return total_index, factors


class CollisionDecisionEngine:
    """Deterministic, threshold-configurable collision risk and action engine."""

    def __init__(self, thresholds: Optional[DecisionThresholds] = None) -> None:
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.thresholds.validate()

    def update_thresholds(self, thresholds: DecisionThresholds) -> None:
        """Validate and apply updated decision thresholds."""
        thresholds.validate()
        self.thresholds = thresholds

    def evaluate(
        self,
        distance_cm: float,
        ir_detected: bool,
        distance_change: float = 0.0,
        relative_velocity: Optional[float] = None,
        enable_simulated_steering: bool = False,
        simulated_left_clear: Optional[bool] = None,
        simulated_right_clear: Optional[bool] = None,
        ir_available: bool = True,
    ) -> DecisionResult:
        """Evaluate sensor inputs and produce an explainable risk and action decision.

        Args:
            distance_cm: Forward ultrasonic distance measurement in centimeters.
            ir_detected: True if the near-field IR obstacle sensor is triggered.
            distance_change: Change in distance from the previous sample (cm).
                Negative values indicate an approaching obstacle.
            relative_velocity: Optional rate of distance change in cm/s.
                Negative values indicate closing speed.
            enable_simulated_steering: When True, permits simulated directional
                evasion commands (GO LEFT / GO RIGHT) using simulated lateral status.
            simulated_left_clear: Simulated left-lane clearance boolean.
            simulated_right_clear: Simulated right-lane clearance boolean.

        Returns:
            DecisionResult containing risk level, recommended action, TTC, and rule reasons.
        """
        if distance_cm < 0:
            raise ValueError(f"distance_cm must be non-negative, got {distance_cm}.")

        t = self.thresholds
        risk = RiskLevel.LOW
        reasons: List[str] = []

        def escalate(candidate: RiskLevel, reason: str) -> None:
            nonlocal risk
            reasons.append(reason)
            if RISK_PRIORITY[candidate] > RISK_PRIORITY[risk]:
                risk = candidate

        # 1. Static distance zones
        if distance_cm <= t.critical_distance_cm:
            escalate(
                RiskLevel.CRITICAL,
                f"Distance {distance_cm:.1f} cm <= critical limit ({t.critical_distance_cm:.1f} cm).",
            )
        elif distance_cm <= t.high_distance_cm:
            escalate(
                RiskLevel.HIGH,
                f"Distance {distance_cm:.1f} cm <= high-risk limit ({t.high_distance_cm:.1f} cm).",
            )
        elif distance_cm <= t.moderate_distance_cm:
            escalate(
                RiskLevel.MODERATE,
                f"Distance {distance_cm:.1f} cm <= moderate limit ({t.moderate_distance_cm:.1f} cm).",
            )

        # 2. Near-field IR obstacle confirmation (only when physical/simulated IR is available)
        if ir_available and ir_detected:
            if distance_cm <= t.ir_critical_distance_cm:
                escalate(
                    RiskLevel.CRITICAL,
                    f"IR obstacle detected at close range ({distance_cm:.1f} cm <= {t.ir_critical_distance_cm:.1f} cm).",
                )
            else:
                escalate(
                    RiskLevel.HIGH,
                    "IR obstacle sensor triggered; near-field obstruction confirmed.",
                )
        elif not ir_available:
            reasons.append("IR channel unavailable (evaluating ultrasonic distance and velocity only).")

        # 3. Stepwise distance change (closing indicator)
        if distance_change <= t.rapid_approach_delta_cm and distance_cm <= t.moderate_distance_cm:
            escalate(
                RiskLevel.HIGH,
                f"Rapid closing delta ({distance_change:+.1f} cm/step <= {t.rapid_approach_delta_cm:.1f} cm).",
            )

        # 4. Relative velocity and Time-To-Collision (TTC) when meaningful closing speed exists
        ttc_s: Optional[float] = None
        if relative_velocity is None or not math.isfinite(relative_velocity):
            ttc_status = "TTC: N/A (Insufficient readings)"
        elif abs(relative_velocity) < t.min_closing_velocity_for_ttc_cm_s:
            ttc_status = (
                f"TTC: N/A (Closing speed < {t.min_closing_velocity_for_ttc_cm_s:.1f} cm/s threshold)"
            )
        elif relative_velocity > 0:
            ttc_status = "TTC: N/A (Not closing)"
        else:
            closing_speed = abs(relative_velocity)
            ttc_s = distance_cm / closing_speed
            ttc_status = f"TTC: {ttc_s:.2f} s"

            if ttc_s <= t.critical_ttc_s or (
                closing_speed >= t.closing_velocity_critical_cm_s and distance_cm <= t.high_distance_cm
            ):
                escalate(
                    RiskLevel.CRITICAL,
                    f"Closing speed {closing_speed:.1f} cm/s yields TTC {ttc_s:.2f} s "
                    f"(<= {t.critical_ttc_s:.2f} s critical TTC).",
                )
            elif ttc_s <= t.high_ttc_s or (
                closing_speed >= t.closing_velocity_high_cm_s and distance_cm <= t.moderate_distance_cm
            ):
                escalate(
                    RiskLevel.HIGH,
                    f"Closing speed {closing_speed:.1f} cm/s yields TTC {ttc_s:.2f} s "
                    f"(<= {t.high_ttc_s:.2f} s high-risk TTC).",
                )
            elif distance_cm <= t.moderate_distance_cm:
                escalate(
                    RiskLevel.MODERATE,
                    f"Obstacle closing at {closing_speed:.1f} cm/s within caution zone.",
                )

        if risk == RiskLevel.LOW:
            ir_note = "IR clear" if ir_available else "IR unavailable"
            reasons.insert(
                0,
                f"Clear forward path: distance {distance_cm:.1f} cm > {t.moderate_distance_cm:.1f} cm, "
                f"{ir_note}, no closing threat.",
            )

        # Baseline action using forward-only real/simulated ultrasonic + IR sensors
        if risk == RiskLevel.CRITICAL:
            baseline_action = VehicleAction.STOP
            action_rationale = (
                f"Action STOP selected: CRITICAL risk triggered (distance <= {t.critical_distance_cm:.1f} cm, "
                f"TTC <= {t.critical_ttc_s:.2f} s, or close-range IR)."
            )
        elif risk == RiskLevel.HIGH:
            baseline_action = VehicleAction.CAUTION
            action_rationale = (
                f"Action CAUTION selected: HIGH risk triggered (e.g. distance <= {t.high_distance_cm:.1f} cm), "
                f"but distance ({distance_cm:.1f} cm) remains above CRITICAL STOP limit ({t.critical_distance_cm:.1f} cm) "
                f"with no critical TTC escalation (<= {t.critical_ttc_s:.2f} s) — slow down and prepare to stop."
            )
        elif risk == RiskLevel.MODERATE:
            baseline_action = VehicleAction.CAUTION
            action_rationale = (
                f"Action CAUTION selected: MODERATE risk (distance <= {t.moderate_distance_cm:.1f} cm) — "
                "maintain safe headway and monitor closing trend."
            )
        else:
            baseline_action = VehicleAction.GO_STRAIGHT
            action_rationale = (
                f"Action GO STRAIGHT selected: LOW risk (distance > {t.moderate_distance_cm:.1f} cm, "
                "no closing collision hazard)."
            )

        reasons.append(action_rationale)

        recommended_action = baseline_action
        is_directional_simulated = False

        # Directional evasion remains strictly simulated unless lateral hardware exists
        if enable_simulated_steering and risk == RiskLevel.HIGH:
            if simulated_left_clear is True and simulated_right_clear is False:
                recommended_action = VehicleAction.GO_LEFT
                is_directional_simulated = True
                reasons.append("[SIMULATED DIRECTIONAL] Left clearance simulated; suggesting GO LEFT.")
            elif simulated_right_clear is True and simulated_left_clear is False:
                recommended_action = VehicleAction.GO_RIGHT
                is_directional_simulated = True
                reasons.append("[SIMULATED DIRECTIONAL] Right clearance simulated; suggesting GO RIGHT.")
            elif simulated_left_clear is True and simulated_right_clear is True:
                recommended_action = VehicleAction.GO_LEFT
                is_directional_simulated = True
                reasons.append("[SIMULATED DIRECTIONAL] Both sides simulated clear; defaulting to GO LEFT.")

        risk_index, risk_factors = compute_collision_risk_index(
            distance_cm=distance_cm,
            ir_detected=ir_detected,
            relative_velocity=relative_velocity,
            ttc_s=ttc_s,
            thresholds=t,
            ir_available=ir_available,
        )

        return DecisionResult(
            risk_level=risk,
            action=recommended_action,
            baseline_action=baseline_action,
            is_directional_simulated=is_directional_simulated,
            time_to_collision_s=ttc_s,
            reasons=reasons,
            risk_index=risk_index,
            risk_factors=risk_factors,
            ttc_status=ttc_status,
            action_rationale=action_rationale,
        )
