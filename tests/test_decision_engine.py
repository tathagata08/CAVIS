"""Tests for the explainable CollisionDecisionEngine."""

import pytest

from cavis.config import DecisionThresholds, RiskLevel, VehicleAction
from cavis.decision_engine import CollisionDecisionEngine


def test_clear_path_returns_low_and_go_straight():
    engine = CollisionDecisionEngine()
    res = engine.evaluate(distance_cm=210.0, ir_detected=False, distance_change=2.0, relative_velocity=8.0)
    assert res.risk_level == RiskLevel.LOW
    assert res.action == VehicleAction.GO_STRAIGHT
    assert res.baseline_action == VehicleAction.GO_STRAIGHT
    assert res.is_directional_simulated is False
    assert res.time_to_collision_s is None
    assert len(res.reasons) >= 1


def test_critical_distance_and_ir_triggers_stop():
    engine = CollisionDecisionEngine()
    res = engine.evaluate(distance_cm=18.0, ir_detected=True, distance_change=-5.0, relative_velocity=-40.0)
    assert res.risk_level == RiskLevel.CRITICAL
    assert res.action == VehicleAction.STOP
    assert res.time_to_collision_s == pytest.approx(18.0 / 40.0)


def test_high_ttc_escalation():
    engine = CollisionDecisionEngine()
    # Distance 90 cm (normally MODERATE), closing at 100 cm/s => TTC 0.9s <= 1.0s => CRITICAL
    res = engine.evaluate(distance_cm=90.0, ir_detected=False, distance_change=-25.0, relative_velocity=-100.0)
    assert res.risk_level == RiskLevel.CRITICAL
    assert res.action == VehicleAction.STOP
    assert res.time_to_collision_s == pytest.approx(0.9)


def test_simulated_directional_evasion_marked_simulated():
    engine = CollisionDecisionEngine()
    res = engine.evaluate(
        distance_cm=55.0,
        ir_detected=False,
        distance_change=-3.0,
        relative_velocity=-12.0,
        enable_simulated_steering=True,
        simulated_left_clear=False,
        simulated_right_clear=True,
    )
    assert res.risk_level == RiskLevel.HIGH
    assert res.baseline_action == VehicleAction.CAUTION
    assert res.action == VehicleAction.GO_RIGHT
    assert res.is_directional_simulated is True
    assert any("SIMULATED DIRECTIONAL" in r for r in res.reasons)


def test_threshold_validation_rejects_inverted_zones():
    bad = DecisionThresholds(critical_distance_cm=80.0, high_distance_cm=60.0, moderate_distance_cm=120.0)
    with pytest.raises(ValueError):
        CollisionDecisionEngine(thresholds=bad)


def test_ir_unavailable_does_not_trigger_ir_escalation():
    engine = CollisionDecisionEngine()
    res = engine.evaluate(
        distance_cm=180.0,
        ir_detected=True,
        distance_change=0.0,
        relative_velocity=0.0,
        ir_available=False,
    )
    assert res.risk_level == RiskLevel.LOW
    assert res.action == VehicleAction.GO_STRAIGHT
    assert any("IR channel unavailable" in r for r in res.reasons)
    assert res.risk_factors["IR Confirmation"] == 0.0


def test_collision_risk_index_bounds_and_explainable_factors():
    engine = CollisionDecisionEngine()
    low_res = engine.evaluate(distance_cm=250.0, ir_detected=False, distance_change=0.0, relative_velocity=5.0)
    crit_res = engine.evaluate(distance_cm=15.0, ir_detected=True, distance_change=-20.0, relative_velocity=-130.0)

    assert 0.0 <= low_res.risk_index <= 100.0
    assert 0.0 <= crit_res.risk_index <= 100.0
    assert low_res.risk_index == pytest.approx(sum(low_res.risk_factors.values()), abs=0.2)
    assert crit_res.risk_index == pytest.approx(sum(crit_res.risk_factors.values()), abs=0.2)
    assert crit_res.risk_index > low_res.risk_index
    assert crit_res.risk_index >= 90.0
    assert set(crit_res.risk_factors.keys()) == {
        "Proximity",
        "Closing Velocity",
        "TTC Urgency",
        "IR Confirmation",
    }


def test_ttc_near_zero_and_missing_velocity_returns_none():
    engine = CollisionDecisionEngine()
    # Zero velocity
    r_zero = engine.evaluate(distance_cm=30.0, ir_detected=False, relative_velocity=0.0, ir_available=False)
    assert r_zero.time_to_collision_s is None
    assert "N/A" in r_zero.ttc_status

    # Noisy near-zero negative jitter (-0.4 cm/s < 2.5 cm/s min threshold) must NOT yield huge TTC (e.g. 75s)
    r_jitter = engine.evaluate(distance_cm=30.0, ir_detected=False, relative_velocity=-0.4, ir_available=False)
    assert r_jitter.time_to_collision_s is None
    assert "N/A" in r_jitter.ttc_status
    assert r_jitter.risk_factors["Closing Velocity"] == 0.0

    # Non-finite velocity
    r_nan = engine.evaluate(distance_cm=30.0, ir_detected=False, relative_velocity=float("nan"), ir_available=False)
    assert r_nan.time_to_collision_s is None
    assert "Insufficient" in r_nan.ttc_status


def test_high_risk_stationary_30cm_explains_caution_action():
    engine = CollisionDecisionEngine()
    res = engine.evaluate(distance_cm=30.0, ir_detected=False, distance_change=0.0, relative_velocity=0.0, ir_available=False)
    assert res.risk_level == RiskLevel.HIGH
    assert res.action == VehicleAction.CAUTION
    assert "CAUTION" in res.action_rationale
    assert "CRITICAL STOP limit" in res.action_rationale
    assert res.action_rationale in res.reasons


def test_min_closing_velocity_threshold_validation():
    bad = DecisionThresholds(min_closing_velocity_for_ttc_cm_s=0.0)
    with pytest.raises(ValueError):
        CollisionDecisionEngine(thresholds=bad)
