"""Tests for simulation and hardware sensor interface abstractions."""

import pytest

from cavis.config import OperatingMode
from cavis.sensors import (
    ESP32SerialSource,
    ESP32WiFiSource,
    SimulationSensorSource,
    parse_esp32_payload,
)


def test_simulation_source_explicitly_marked_simulated():
    sim = SimulationSensorSource(seed=7)
    r1 = sim.next_reading(scenario="Approaching Obstacle")
    r2 = sim.next_reading(scenario="Approaching Obstacle")
    assert r1.is_simulated is True
    assert r1.mode == OperatingMode.SIMULATION
    assert r1.relative_velocity is None
    assert r2.relative_velocity is not None
    assert sim.status("Approaching Obstacle").is_simulated is True


def test_parse_esp32_json_and_csv_payloads():
    json_reading = parse_esp32_payload(
        '{"distance_cm": 48.5, "ir_detected": 1, "relative_velocity": -32.0}',
        prev_distance_cm=56.5,
        dt_seconds=0.25,
        mode=OperatingMode.HARDWARE_SERIAL,
        source_label="ESP32 Serial (COM3)",
    )
    assert json_reading.is_simulated is False
    assert json_reading.distance_cm == 48.5
    assert json_reading.ir_detected is True
    assert json_reading.distance_change == -8.0
    assert json_reading.relative_velocity == -32.0

    csv_reading = parse_esp32_payload(
        "120.0,0",
        prev_distance_cm=130.0,
        dt_seconds=0.25,
        mode=OperatingMode.HARDWARE_WIFI,
        source_label="ESP32 Wi-Fi",
    )
    assert csv_reading.distance_cm == 120.0
    assert csv_reading.ir_detected is False
    assert csv_reading.distance_change == -10.0
    assert csv_reading.relative_velocity == -40.0


def test_hardware_sources_never_fake_connection():
    serial_src = ESP32SerialSource()
    assert serial_src.is_connected is False
    assert serial_src.status().connected is False
    ok, _ = serial_src.connect(port="")
    assert ok is False

    wifi_src = ESP32WiFiSource(endpoint_url="invalid-url")
    reading, err = wifi_src.poll_reading(timeout=0.2)
    assert reading is None
    assert err is not None
    assert wifi_src.status().connected is False


def test_esp32_ir_unavailable_and_null_distance_handling():
    reading = parse_esp32_payload(
        '{"distance_cm":42.5,"ir_detected":false,"ir_available":false,"timestamp":123456}',
        prev_distance_cm=None,
        dt_seconds=0.25,
        mode=OperatingMode.HARDWARE_WIFI,
        source_label="ESP32 Wi-Fi",
    )
    assert reading.distance_cm == 42.5
    assert reading.ir_detected is False
    assert reading.ir_available is False
    assert reading.device_timestamp_ms == 123456
    assert reading.is_simulated is False

    # Null distance_cm (ultrasonic echo timeout) must raise rather than fabricating a number
    with pytest.raises(ValueError):
        parse_esp32_payload(
            '{"distance_cm":null,"ir_detected":false,"ir_available":false,"timestamp":123456}',
            prev_distance_cm=42.5,
            dt_seconds=0.25,
            mode=OperatingMode.HARDWARE_SERIAL,
            source_label="ESP32 Serial (COM9)",
        )


def test_serial_source_reports_connected_only_after_telemetry_received():
    class FakeSerial:
        def __init__(self, lines):
            self._lines = list(lines)
            self.is_open = True
            self.in_waiting = 0

        def readline(self):
            return self._lines.pop(0) if self._lines else b""

        def close(self):
            self.is_open = False

    src = ESP32SerialSource()
    src.port = "COM9"
    src._serial = FakeSerial([b'{"distance_cm":42.5,"ir_detected":false,"ir_available":false,"timestamp":123456}\n'])

    # Port open, but no telemetry received yet -> must NOT report HARDWARE CONNECTED
    pre_status = src.status()
    assert pre_status.connected is False
    assert "AWAITING TELEMETRY" in pre_status.status_text

    reading, err = src.read_reading()
    assert err is None
    assert reading is not None
    assert reading.distance_cm == 42.5
    assert reading.ir_available is False

    post_status = src.status()
    assert post_status.connected is True
    assert post_status.status_text == "HARDWARE CONNECTED (COM9)"


def test_esp32_ir_available_true_payload_parsing():
    hit = parse_esp32_payload(
        '{"distance_cm":24.50,"ir_detected":true,"ir_available":true,"timestamp":123456}',
        prev_distance_cm=30.0,
        dt_seconds=0.25,
        mode=OperatingMode.HARDWARE_SERIAL,
        source_label="ESP32 Serial (COM9)",
    )
    assert hit.distance_cm == 24.5
    assert hit.ir_available is True
    assert hit.ir_detected is True
    assert hit.device_timestamp_ms == 123456

    clear = parse_esp32_payload(
        '{"distance_cm":85.00,"ir_detected":false,"ir_available":true,"timestamp":123706}',
        prev_distance_cm=24.5,
        dt_seconds=0.25,
        mode=OperatingMode.HARDWARE_WIFI,
        source_label="ESP32 Wi-Fi",
    )
    assert clear.ir_available is True
    assert clear.ir_detected is False
