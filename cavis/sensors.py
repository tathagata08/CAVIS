"""Sensor data models, realistic simulation source, and ESP32 hardware interfaces."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
import serial
import serial.tools.list_ports

from cavis.config import DEFAULT_SENSOR_LIMITS, OperatingMode, SensorLimits


@dataclass(frozen=True)
class SensorReading:
    """Single telemetry sample from either simulation or ESP32 hardware."""

    timestamp: datetime
    distance_cm: float
    ir_detected: bool
    distance_change: float
    relative_velocity: Optional[float]
    mode: OperatingMode
    is_simulated: bool
    source_label: str
    simulated_left_clear: Optional[bool] = None
    simulated_right_clear: Optional[bool] = None
    ir_available: bool = True
    device_timestamp_ms: Optional[int] = None


@dataclass(frozen=True)
class ConnectivityStatus:
    """Explicit sensor connectivity status distinguishing simulation from hardware."""

    connected: bool
    mode: OperatingMode
    status_text: str
    is_simulated: bool
    detail: str


class SimulationSensorSource:
    """Generates clearly labelled synthetic ultrasonic + IR telemetry streams."""

    SCENARIOS = [
        "Approaching Obstacle",
        "Normal Cruise",
        "Sudden Cut-In",
        "Close-Range IR Trigger",
        "Manual Override",
    ]

    def __init__(
        self,
        seed: int = 42,
        limits: SensorLimits = DEFAULT_SENSOR_LIMITS,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.limits = limits
        self.step_index: int = 0
        self.prev_distance_cm: Optional[float] = None
        self.last_timestamp: Optional[datetime] = None

    def reset(self) -> None:
        """Reset simulation step state."""
        self.step_index = 0
        self.prev_distance_cm = None
        self.last_timestamp = None

    def status(self, scenario: str) -> ConnectivityStatus:
        """Return explicit status indicating telemetry is simulated."""
        return ConnectivityStatus(
            connected=True,
            mode=OperatingMode.SIMULATION,
            status_text="SIMULATION ACTIVE (SYNTHETIC DATA)",
            is_simulated=True,
            detail=f"Scenario: {scenario} | No physical ESP32 attached",
        )

    def next_reading(
        self,
        scenario: str = "Approaching Obstacle",
        manual_distance_cm: float = 120.0,
        manual_ir_detected: bool = False,
        manual_relative_velocity: float = 0.0,
        simulated_left_clear: bool = True,
        simulated_right_clear: bool = False,
    ) -> SensorReading:
        """Produce the next simulated telemetry reading for the selected scenario."""
        now = datetime.now(timezone.utc)
        dt = self.limits.sample_interval_s

        if scenario == "Manual Override":
            distance_cm = float(
                np.clip(manual_distance_cm, self.limits.min_distance_cm, self.limits.max_distance_cm)
            )
            ir_detected = bool(manual_ir_detected)
            distance_change = (
                distance_cm - self.prev_distance_cm
                if self.prev_distance_cm is not None
                else manual_relative_velocity * dt
            )
            relative_velocity = float(manual_relative_velocity)
        else:
            distance_cm, ir_detected = self._simulate_scenario_point(scenario)
            if self.prev_distance_cm is None:
                distance_change = 0.0
                relative_velocity = None
            else:
                distance_change = round(distance_cm - self.prev_distance_cm, 2)
                relative_velocity = round(distance_change / dt, 2)

        self.prev_distance_cm = distance_cm
        self.last_timestamp = now
        self.step_index += 1

        return SensorReading(
            timestamp=now,
            distance_cm=round(distance_cm, 2),
            ir_detected=ir_detected,
            distance_change=round(distance_change, 2),
            relative_velocity=relative_velocity,
            mode=OperatingMode.SIMULATION,
            is_simulated=True,
            source_label=f"SIMULATION ({scenario})",
            simulated_left_clear=simulated_left_clear,
            simulated_right_clear=simulated_right_clear,
        )

    def _simulate_scenario_point(self, scenario: str) -> Tuple[float, bool]:
        """Compute synthetic distance and IR state for named driving scenarios."""
        t = self.step_index
        noise = float(self.rng.normal(0.0, 1.8))

        if scenario == "Normal Cruise":
            base = 185.0 + 35.0 * math.sin(t * 0.18)
            distance = base + noise
            ir_detected = False
        elif scenario == "Approaching Obstacle":
            # Smooth cyclic approach from ~220 cm down to ~14 cm then clearing
            cycle = t % 45
            if cycle < 32:
                base = 220.0 - cycle * 6.4
            else:
                base = 15.0 + (cycle - 32) * 15.5
            distance = base + noise
            ir_detected = distance <= 26.0 or (distance <= 32.0 and self.rng.random() < 0.45)
        elif scenario == "Sudden Cut-In":
            cycle = t % 30
            if cycle < 10:
                base = 175.0 + noise
            elif cycle < 18:
                base = 175.0 - (cycle - 9) * 19.0 + noise
            elif cycle < 24:
                base = 22.0 + noise * 0.6
            else:
                base = 90.0 + (cycle - 24) * 16.0 + noise
            distance = base
            ir_detected = distance <= 28.0
        elif scenario == "Close-Range IR Trigger":
            base = 24.0 + 10.0 * math.sin(t * 0.35) + noise * 0.7
            distance = base
            ir_detected = distance <= 29.0
        else:
            raise ValueError(f"Unknown simulation scenario: {scenario}")

        clamped = float(np.clip(distance, self.limits.min_distance_cm, self.limits.max_distance_cm))
        return clamped, bool(ir_detected)


def parse_esp32_payload(
    raw_payload: str,
    prev_distance_cm: Optional[float],
    dt_seconds: float,
    mode: OperatingMode,
    source_label: str,
    limits: SensorLimits = DEFAULT_SENSOR_LIMITS,
) -> SensorReading:
    """Parse a JSON or CSV telemetry line from an ESP32 microcontroller.

    Supported formats:
        JSON: {"distance_cm": 42.5, "ir_detected": false, "timestamp": 123456}
              (optional keys: "ir_available": false, "relative_velocity": -24.5)
        CSV:  54.2,0  (distance_cm,ir_detected)
    """
    text = raw_payload.strip()
    if not text:
        raise ValueError("Empty telemetry payload received from ESP32.")

    rel_vel: Optional[float] = None
    ir_available = True
    device_ts_ms: Optional[int] = None

    if text.startswith("{"):
        data = json.loads(text)
        if "distance_cm" not in data or "ir_detected" not in data:
            raise ValueError("ESP32 JSON payload must contain 'distance_cm' and 'ir_detected'.")
        if data["distance_cm"] is None:
            raise ValueError("ESP32 reported null distance_cm (ultrasonic echo timeout).")
        distance_cm = float(data["distance_cm"])
        if math.isnan(distance_cm) or math.isinf(distance_cm):
            raise ValueError("ESP32 reported non-finite distance_cm.")

        raw_ir = data["ir_detected"]
        if raw_ir is None:
            ir_available = False
            ir_detected = False
        else:
            ir_detected = bool(int(raw_ir)) if isinstance(raw_ir, (int, str)) else bool(raw_ir)

        if "ir_available" in data and data["ir_available"] is not None:
            raw_avail = data["ir_available"]
            ir_available = bool(int(raw_avail)) if isinstance(raw_avail, (int, str)) else bool(raw_avail)
            if not ir_available:
                ir_detected = False

        if "relative_velocity" in data and data["relative_velocity"] is not None:
            rel_vel = float(data["relative_velocity"])
        if "timestamp" in data and isinstance(data["timestamp"], (int, float)):
            device_ts_ms = int(data["timestamp"])
    else:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) < 2:
            raise ValueError(f"Malformed ESP32 CSV payload: {text!r}")
        distance_cm = float(parts[0])
        if parts[1].lower() in ("na", "none", "null", ""):
            ir_available = False
            ir_detected = False
        else:
            ir_detected = bool(int(parts[1]))
        if len(parts) >= 3 and parts[2]:
            rel_vel = float(parts[2])

    distance_cm = float(np.clip(distance_cm, limits.min_distance_cm, limits.max_distance_cm))
    distance_change = 0.0 if prev_distance_cm is None else round(distance_cm - prev_distance_cm, 2)
    if rel_vel is None and prev_distance_cm is not None and dt_seconds > 1e-3:
        rel_vel = round(distance_change / dt_seconds, 2)

    return SensorReading(
        timestamp=datetime.now(timezone.utc),
        distance_cm=round(distance_cm, 2),
        ir_detected=ir_detected,
        distance_change=distance_change,
        relative_velocity=rel_vel,
        mode=mode,
        is_simulated=False,
        source_label=source_label,
        ir_available=ir_available,
        device_timestamp_ms=device_ts_ms,
    )


class ESP32SerialSource:
    """USB Serial telemetry receiver for ESP32 hardware integration."""

    def __init__(self, limits: SensorLimits = DEFAULT_SENSOR_LIMITS) -> None:
        self.limits = limits
        self._serial: Optional[serial.Serial] = None
        self.port: Optional[str] = None
        self.baudrate: int = 115200
        self.prev_distance_cm: Optional[float] = None
        self.last_timestamp: Optional[datetime] = None
        self.last_error: Optional[str] = None
        self.has_received_telemetry: bool = False

    @staticmethod
    def list_available_ports() -> List[str]:
        """Enumerate OS serial ports available for ESP32 connection."""
        return [p.device for p in serial.tools.list_ports.comports()]

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and self._serial.is_open

    def status(self) -> ConnectivityStatus:
        """Return honest hardware serial connectivity state.

        Reports HARDWARE CONNECTED only after valid telemetry has been received.
        """
        if self.is_connected and self.port and self.has_received_telemetry:
            return ConnectivityStatus(
                connected=True,
                mode=OperatingMode.HARDWARE_SERIAL,
                status_text=f"HARDWARE CONNECTED ({self.port})",
                is_simulated=False,
                detail=f"USB Serial @ {self.baudrate} baud — Live telemetry active",
            )
        if self.is_connected and self.port:
            detail = self.last_error or f"Port {self.port} open @ {self.baudrate} baud; awaiting valid telemetry."
            return ConnectivityStatus(
                connected=False,
                mode=OperatingMode.HARDWARE_SERIAL,
                status_text=f"AWAITING TELEMETRY ({self.port})",
                is_simulated=False,
                detail=detail,
            )
        detail = self.last_error or "No physical ESP32 connected over USB serial."
        return ConnectivityStatus(
            connected=False,
            mode=OperatingMode.HARDWARE_SERIAL,
            status_text="HARDWARE DISCONNECTED",
            is_simulated=False,
            detail=detail,
        )

    def connect(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> Tuple[bool, str]:
        """Attempt to open a USB serial connection to the ESP32."""
        self.disconnect()
        if not port:
            self.last_error = "No serial port specified."
            return False, self.last_error
        try:
            self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
            try:
                self._serial.reset_input_buffer()
            except OSError:
                pass
            self.port = port
            self.baudrate = baudrate
            self.has_received_telemetry = False
            self.last_error = None
            return True, f"Opened {port} @ {baudrate} baud; awaiting telemetry frame."
        except (serial.SerialException, OSError, ValueError) as exc:
            self._serial = None
            self.port = None
            self.has_received_telemetry = False
            self.last_error = f"Serial connection failed: {exc}"
            return False, self.last_error

    def disconnect(self) -> None:
        """Close the active serial connection if open."""
        if self._serial is not None:
            try:
                self._serial.close()
            except OSError:
                pass
        self._serial = None
        self.prev_distance_cm = None
        self.last_timestamp = None
        self.has_received_telemetry = False

    def read_reading(self) -> Tuple[Optional[SensorReading], Optional[str]]:
        """Read and parse the latest telemetry line from the connected ESP32."""
        if not self.is_connected or self._serial is None:
            return None, "ESP32 serial device is not connected."
        try:
            # Drain queued serial lines so we process the newest frame rather than stale buffer
            latest_line = ""
            waiting = getattr(self._serial, "in_waiting", 0)
            if isinstance(waiting, int) and waiting > 0:
                chunk = self._serial.read(waiting).decode("utf-8", errors="replace")
                lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
                for ln in reversed(lines):
                    if ln.startswith("{") or "," in ln:
                        latest_line = ln
                        break
            if not latest_line:
                for _ in range(4):
                    candidate = self._serial.readline().decode("utf-8", errors="replace").strip()
                    if not candidate:
                        break
                    if candidate.startswith("{") or "," in candidate:
                        latest_line = candidate
                        break

            if not latest_line:
                return None, "No valid telemetry frame received before serial timeout."

            now = datetime.now(timezone.utc)
            dt = (
                (now - self.last_timestamp).total_seconds()
                if self.last_timestamp is not None
                else self.limits.sample_interval_s
            )
            reading = parse_esp32_payload(
                raw_payload=latest_line,
                prev_distance_cm=self.prev_distance_cm,
                dt_seconds=dt,
                mode=OperatingMode.HARDWARE_SERIAL,
                source_label=f"ESP32 Serial ({self.port})",
                limits=self.limits,
            )
            self.prev_distance_cm = reading.distance_cm
            self.last_timestamp = now
            self.has_received_telemetry = True
            self.last_error = None
            return reading, None
        except serial.SerialException as exc:
            self.has_received_telemetry = False
            self.last_error = f"Serial connection lost: {exc}"
            return None, self.last_error
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            self.last_error = f"Serial read error: {exc}"
            return None, self.last_error


class ESP32WiFiSource:
    """HTTP/JSON Wi-Fi telemetry client for future ESP32 hardware integration."""

    def __init__(self, endpoint_url: str = "http://192.168.4.1/telemetry", limits: SensorLimits = DEFAULT_SENSOR_LIMITS) -> None:
        self.endpoint_url = endpoint_url
        self.limits = limits
        self.prev_distance_cm: Optional[float] = None
        self.last_timestamp: Optional[datetime] = None
        self.last_connected: bool = False
        self.last_error: Optional[str] = None

    def status(self) -> ConnectivityStatus:
        """Return honest Wi-Fi endpoint connectivity state."""
        if self.last_connected:
            return ConnectivityStatus(
                connected=True,
                mode=OperatingMode.HARDWARE_WIFI,
                status_text="HARDWARE CONNECTED (WI-FI)",
                is_simulated=False,
                detail=f"Polling {self.endpoint_url}",
            )
        detail = self.last_error or f"Awaiting reachable ESP32 endpoint at {self.endpoint_url}."
        return ConnectivityStatus(
            connected=False,
            mode=OperatingMode.HARDWARE_WIFI,
            status_text="HARDWARE DISCONNECTED (WI-FI)",
            is_simulated=False,
            detail=detail,
        )

    def poll_reading(self, timeout: float = 1.5) -> Tuple[Optional[SensorReading], Optional[str]]:
        """Poll the configured ESP32 HTTP telemetry endpoint."""
        if not self.endpoint_url.startswith(("http://", "https://")):
            self.last_connected = False
            self.last_error = "Endpoint URL must start with http:// or https://."
            return None, self.last_error
        try:
            with urllib.request.urlopen(self.endpoint_url, timeout=timeout) as response:
                payload = response.read().decode("utf-8", errors="replace")
            now = datetime.now(timezone.utc)
            dt = (
                (now - self.last_timestamp).total_seconds()
                if self.last_timestamp is not None
                else self.limits.sample_interval_s
            )
            reading = parse_esp32_payload(
                raw_payload=payload,
                prev_distance_cm=self.prev_distance_cm,
                dt_seconds=dt,
                mode=OperatingMode.HARDWARE_WIFI,
                source_label=f"ESP32 Wi-Fi ({self.endpoint_url})",
                limits=self.limits,
            )
            self.prev_distance_cm = reading.distance_cm
            self.last_timestamp = now
            self.last_connected = True
            self.last_error = None
            return reading, None
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
            self.last_connected = False
            self.last_error = f"Wi-Fi telemetry unreachable: {exc}"
            return None, self.last_error
