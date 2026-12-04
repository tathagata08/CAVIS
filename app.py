"""CAVIS — Collision Avoidance Vehicle Intelligence System Dashboard.

Automotive-grade dark engineering interface for sensor telemetry monitoring,
explainable collision-risk decision making, synthetic dataset exploration,
and reproducible machine learning evaluation.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cavis.analytics import (
    calculate_stopping_distance,
    compute_sensor_reliability,
    compute_telemetry_series,
    detect_obstacle_encounters,
    summarize_historical_analytics,
)
from cavis.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LARGE_DATASET_ROWS,
    DEFAULT_METADATA_PATH,
    DEFAULT_PARQUET_PATH,
    DEFAULT_THRESHOLDS,
    DecisionThresholds,
    EXTENDED_ML_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    MAX_LARGE_DATASET_ROWS,
    OperatingMode,
    RISK_COLORS,
    RISK_ORDER,
    RiskLevel,
    TRAINING_SUBSET_SIZES,
    VehicleAction,
)
from cavis.dataset import (
    DatasetMetadata,
    LABEL_METHODOLOGY_DOC,
    NUMERIC_STAT_COLUMNS,
    SCENARIO_TYPES,
    SYNTHETIC_DATA_NOTICE,
    export_parquet_to_csv,
    generate_large_synthetic_dataset,
    get_correlation_matrix,
    load_or_compute_parquet_metadata,
    read_parquet_page,
    sample_parquet_dataset,
    sample_scenario_grouped_subset,
    save_synthetic_dataset_parquet,
)
from cavis.decision_engine import CollisionDecisionEngine, DecisionResult
from cavis.ml_pipeline import (
    ExperimentResults,
    predict_single_sample,
    run_scaling_benchmark,
    train_and_evaluate_models,
)
from cavis.sensors import (
    ConnectivityStatus,
    ESP32SerialSource,
    ESP32WiFiSource,
    SensorReading,
    SimulationSensorSource,
)

# ---------------------------------------------------------------------------
# Page Config & Automotive Dark Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CAVIS | Collision Avoidance Control Centre",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B0F14;
        color: #E5E7EB;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F151E;
        border-right: 1px solid #1F2937;
    }
    .cavis-header {
        background: linear-gradient(90deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1F2937;
        border-left: 4px solid #38BDF8;
        border-radius: 6px;
        padding: 14px 20px;
        margin-bottom: 16px;
    }
    .cavis-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #F9FAFB;
        margin: 0;
        font-family: 'Consolas', 'Courier New', monospace;
    }
    .cavis-subtitle {
        font-size: 0.84rem;
        color: #9CA3AF;
        margin-top: 4px;
    }
    .telemetry-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 6px;
        padding: 14px 16px;
        min-height: 112px;
    }
    .telemetry-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9CA3AF;
        margin-bottom: 6px;
    }
    .telemetry-value {
        font-size: 1.75rem;
        font-weight: 700;
        font-family: 'Consolas', 'Courier New', monospace;
        color: #F9FAFB;
        line-height: 1.15;
    }
    .telemetry-sub {
        font-size: 0.78rem;
        color: #9CA3AF;
        margin-top: 6px;
        font-family: 'Consolas', 'Courier New', monospace;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        font-family: 'Consolas', 'Courier New', monospace;
    }
    .notice-box {
        background-color: #111827;
        border: 1px solid #374151;
        border-left: 4px solid #F59E0B;
        border-radius: 4px;
        padding: 10px 14px;
        font-size: 0.85rem;
        color: #E5E7EB;
        margin-bottom: 14px;
    }
    .hardware-warn-box {
        background-color: #1A1114;
        border: 1px solid #7F1D1D;
        border-left: 4px solid #EF4444;
        border-radius: 4px;
        padding: 12px 16px;
        font-size: 0.86rem;
        color: #FCA5A5;
        margin-bottom: 14px;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
        letter-spacing: 0.03em;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#111827",
    plot_bgcolor="#0B0F14",
    font=dict(color="#E5E7EB", family="Consolas, monospace"),
    margin=dict(l=40, r=20, t=42, b=36),
)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    if "sim_source" not in st.session_state:
        st.session_state.sim_source = SimulationSensorSource(seed=42)
    if "serial_source" not in st.session_state:
        st.session_state.serial_source = ESP32SerialSource()
    if "wifi_source" not in st.session_state:
        st.session_state.wifi_source = ESP32WiFiSource()
    if "thresholds" not in st.session_state:
        st.session_state.thresholds = DecisionThresholds()
    if "telemetry_history" not in st.session_state:
        st.session_state.telemetry_history = []
    if "event_log" not in st.session_state:
        st.session_state.event_log = []
    if "last_reading" not in st.session_state:
        st.session_state.last_reading = None
    if "last_decision" not in st.session_state:
        st.session_state.last_decision = None
    if "last_hw_error" not in st.session_state:
        st.session_state.last_hw_error = None
    if "active_parquet_path" not in st.session_state:
        st.session_state.active_parquet_path = DEFAULT_PARQUET_PATH
    if "dataset_meta" not in st.session_state or "viz_sample_df" not in st.session_state:
        if DEFAULT_PARQUET_PATH.exists():
            st.session_state.dataset_meta = load_or_compute_parquet_metadata(
                DEFAULT_PARQUET_PATH, DEFAULT_METADATA_PATH
            )
            st.session_state.viz_sample_df = sample_parquet_dataset(
                DEFAULT_PARQUET_PATH, sample_size=20_000, seed=42
            )
        else:
            # Fast lightweight fallback until a 2M+ Parquet file is generated
            fallback_path = DEFAULT_PARQUET_PATH.parent / "cavis_synthetic_bootstrap.parquet"
            st.session_state.active_parquet_path = fallback_path
            st.session_state.dataset_meta = save_synthetic_dataset_parquet(
                output_path=fallback_path,
                n_samples=20_000,
                seed=42,
                chunk_size=10_000,
                missing_rate=0.02,
            )
            st.session_state.viz_sample_df = sample_parquet_dataset(
                fallback_path, sample_size=20_000, seed=42
            )
    if "ml_results" not in st.session_state:
        init_ml_df = sample_scenario_grouped_subset(
            st.session_state.active_parquet_path, target_rows=10_000, seed=42
        )
        st.session_state.ml_results = train_and_evaluate_models(
            init_ml_df,
            test_size=0.2,
            random_state=42,
            feature_columns=EXTENDED_ML_FEATURE_COLUMNS,
            use_group_split=True,
        )
    if "scaling_benchmark_df" not in st.session_state:
        st.session_state.scaling_benchmark_df = None
    if "poll_stats" not in st.session_state:
        st.session_state.poll_stats = {
            "sim_attempts": 0,
            "sim_invalid": 0,
            "hw_attempts": 0,
            "hw_invalid": 0,
        }


def append_telemetry_record(
    reading: SensorReading,
    decision: DecisionResult,
    max_history: int = 300,
    max_events: int = 200,
) -> None:
    """Append telemetry sample and structured event log entry to session state."""
    st.session_state.last_reading = reading
    st.session_state.last_decision = decision

    st.session_state.telemetry_history.append(
        {
            "timestamp": reading.timestamp.strftime("%H:%M:%S"),
            "timestamp_iso": reading.timestamp.isoformat(),
            "epoch_s": reading.timestamp.timestamp(),
            "distance_cm": reading.distance_cm,
            "ir_detected": int(reading.ir_detected),
            "ir_available": reading.ir_available,
            "distance_change": reading.distance_change,
            "relative_velocity": reading.relative_velocity,
            "time_to_collision_s": decision.time_to_collision_s,
            "risk_level": decision.risk_level.value,
            "risk_index": decision.risk_index,
            "risk_factors": decision.risk_factors,
            "action": decision.action.value,
            "is_simulated": reading.is_simulated,
            "source": reading.source_label,
        }
    )
    if len(st.session_state.telemetry_history) > max_history:
        st.session_state.telemetry_history = st.session_state.telemetry_history[-max_history:]

    event_summary = decision.reasons[0] if decision.reasons else ""
    ir_log_label = (
        "UNAVAILABLE"
        if not reading.ir_available
        else ("TRIGGERED" if reading.ir_detected else "CLEAR")
    )
    st.session_state.event_log.insert(
        0,
        {
            "Time (UTC)": reading.timestamp.strftime("%H:%M:%S"),
            "Source": reading.source_label,
            "Distance (cm)": reading.distance_cm,
            "IR": ir_log_label,
            "Velocity (cm/s)": (
                f"{reading.relative_velocity:+.1f}"
                if reading.relative_velocity is not None
                else "N/A"
            ),
            "Risk": decision.risk_level.value,
            "Risk Index": f"{decision.risk_index:.1f}",
            "Action": (
                f"{decision.action.value} [SIM]"
                if decision.is_directional_simulated
                else decision.action.value
            ),
            "Primary Reason": event_summary,
        },
    )
    if len(st.session_state.event_log) > max_events:
        st.session_state.event_log = st.session_state.event_log[:max_events]


def render_metric_card(
    label: str,
    value: str,
    subtext: str,
    accent_color: str = "#38BDF8",
) -> str:
    return (
        f'<div class="telemetry-card" style="border-top: 3px solid {accent_color};">'
        f'<div class="telemetry-label">{label}</div>'
        f'<div class="telemetry-value" style="color: {accent_color};">{value}</div>'
        f'<div class="telemetry-sub">{subtext}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def build_distance_history_chart(
    history_df: pd.DataFrame,
    thresholds: DecisionThresholds,
    is_simulated: bool,
    display_window: int = 40,
    show_median_filter: bool = True,
) -> go.Figure:
    fig = go.Figure()

    # Safety zone bands
    fig.add_hrect(
        y0=0,
        y1=thresholds.critical_distance_cm,
        fillcolor="rgba(239, 68, 68, 0.12)",
        line_width=0,
        annotation_text="CRITICAL <= " + f"{thresholds.critical_distance_cm:.0f} cm",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#FCA5A5"),
    )
    fig.add_hrect(
        y0=thresholds.critical_distance_cm,
        y1=thresholds.high_distance_cm,
        fillcolor="rgba(249, 115, 22, 0.09)",
        line_width=0,
        annotation_text="HIGH <= " + f"{thresholds.high_distance_cm:.0f} cm",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#FDBA74"),
    )
    fig.add_hrect(
        y0=thresholds.high_distance_cm,
        y1=thresholds.moderate_distance_cm,
        fillcolor="rgba(245, 158, 11, 0.07)",
        line_width=0,
        annotation_text="MODERATE <= " + f"{thresholds.moderate_distance_cm:.0f} cm",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#FCD34D"),
    )

    y_upper = 260.0
    if not history_df.empty:
        enriched = compute_telemetry_series(
            history_df.to_dict("records"),
            moving_avg_window=5,
            median_window=5,
            min_closing_velocity_cm_s=thresholds.min_closing_velocity_for_ttc_cm_s,
        )
        plot_df = enriched.tail(max(5, int(display_window))).copy()
        if "timestamp_iso" in plot_df.columns and plot_df["timestamp_iso"].notna().all():
            x_vals = pd.to_datetime(plot_df["timestamp_iso"], utc=True)
            is_dt_axis = True
        else:
            x_vals = plot_df["sample_idx"]
            is_dt_axis = False

        y_upper = max(260.0, float(plot_df["distance_cm"].max()) + 25.0)

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=plot_df["distance_cm"],
                mode="lines+markers",
                name="Raw Distance (cm)",
                line=dict(color="#38BDF8", width=2.0),
                marker=dict(
                    size=6,
                    color=[RISK_COLORS.get(r, "#38BDF8") for r in plot_df["risk_level"]],
                    line=dict(width=1, color="#0B0F14"),
                ),
                hovertemplate="Time: %{x}<br>Raw Distance: %{y:.1f} cm<extra></extra>",
            )
        )

        if show_median_filter and "distance_median" in plot_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=plot_df["distance_median"],
                    mode="lines",
                    name="Median Filter (w=5, cm)",
                    line=dict(color="#10B981", width=2.2, dash="dash"),
                    hovertemplate="Time: %{x}<br>Median Filtered: %{y:.1f} cm<extra></extra>",
                )
            )

        startup_spikes = plot_df[plot_df["is_startup_transient"]]
        if not startup_spikes.empty:
            sx = pd.to_datetime(startup_spikes["timestamp_iso"], utc=True) if is_dt_axis else startup_spikes["sample_idx"]
            fig.add_trace(
                go.Scatter(
                    x=sx,
                    y=startup_spikes["distance_cm"],
                    mode="markers",
                    name="Startup Transient (Raw)",
                    marker=dict(symbol="triangle-up", size=11, color="#F59E0B", line=dict(width=1.5, color="#0B0F14")),
                )
            )

        runtime_spikes = plot_df[plot_df["is_anomaly"] & (~plot_df["is_startup_transient"])]
        if not runtime_spikes.empty:
            rx = pd.to_datetime(runtime_spikes["timestamp_iso"], utc=True) if is_dt_axis else runtime_spikes["sample_idx"]
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=runtime_spikes["distance_cm"],
                    mode="markers",
                    name="Spike Anomaly",
                    marker=dict(symbol="x", size=10, color="#EF4444", line=dict(width=2)),
                )
            )

        ir_hits = plot_df[plot_df["ir_detected"] == 1]
        if not ir_hits.empty:
            ix = pd.to_datetime(ir_hits["timestamp_iso"], utc=True) if is_dt_axis else ir_hits["sample_idx"]
            fig.add_trace(
                go.Scatter(
                    x=ix,
                    y=ir_hits["distance_cm"],
                    mode="markers",
                    name="IR Triggered",
                    marker=dict(symbol="diamond-open", size=12, color="#EF4444", line=dict(width=2)),
                )
            )
    else:
        is_dt_axis = False

    source_tag = "SIMULATED STREAM" if is_simulated else "ESP32 HARDWARE STREAM"
    xaxis_cfg = dict(gridcolor="#1F2937", nticks=6, tickangle=0, automargin=True)
    if is_dt_axis:
        xaxis_cfg["tickformat"] = "%H:%M:%S"

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B0F14",
        font=dict(color="#E5E7EB", family="Consolas, monospace"),
        margin=dict(l=48, r=20, t=68, b=42),
        title=dict(text=f"Forward Ultrasonic Distance ({source_tag} — Last {int(display_window)} Samples)", y=0.96),
        xaxis_title="Time (UTC)" if is_dt_axis else "Sample Index",
        yaxis_title="Distance (cm)",
        yaxis=dict(range=[0, y_upper], gridcolor="#1F2937"),
        xaxis=xaxis_cfg,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=390,
    )
    return fig


def build_confusion_matrix_figure(cm: np.ndarray, model_name: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=RISK_ORDER,
            y=RISK_ORDER,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#F9FAFB"),
            showscale=False,
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted Risk Level",
        yaxis_title="Synthetic Ground-Truth Risk",
        yaxis=dict(autorange="reversed"),
        height=340,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("### CONTROL MODE")
        mode_choice = st.radio(
            "Telemetry Source",
            [
                "Simulation Mode (Synthetic)",
                "Hardware Mode — ESP32 USB Serial",
                "Hardware Mode — ESP32 Wi-Fi HTTP",
            ],
            index=0,
        )

        st.divider()
        controls = {"mode_choice": mode_choice}

        if mode_choice == "Simulation Mode (Synthetic)":
            st.markdown("### SIMULATION PARAMETERS")
            scenario = st.selectbox("Driving Scenario", SimulationSensorSource.SCENARIOS, index=0)
            controls["scenario"] = scenario

            if scenario == "Manual Override":
                controls["manual_distance"] = st.slider("Ultrasonic Distance (cm)", 2.0, 400.0, 85.0, 1.0)
                controls["manual_ir"] = st.checkbox("IR Obstacle Triggered", value=False)
                controls["manual_velocity"] = st.slider("Relative Velocity (cm/s)", -180.0, 120.0, -35.0, 5.0)
            else:
                controls["manual_distance"] = 120.0
                controls["manual_ir"] = False
                controls["manual_velocity"] = 0.0

            st.markdown("#### Simulated Directional Evasion")
            enable_dir = st.checkbox(
                "Enable Simulated GO LEFT / GO RIGHT",
                value=False,
                help="Directional steering remains simulated until physical lateral sensors are attached.",
            )
            controls["enable_simulated_steering"] = enable_dir
            if enable_dir:
                controls["sim_left_clear"] = st.checkbox("Simulated Left Clear", value=True)
                controls["sim_right_clear"] = st.checkbox("Simulated Right Clear", value=False)
            else:
                controls["sim_left_clear"] = None
                controls["sim_right_clear"] = None

            st.markdown("#### Stream Execution")
            col_a, col_b = st.columns(2)
            controls["step_once"] = col_a.button("Step Frame", use_container_width=True)
            controls["reset_stream"] = col_b.button("Reset", use_container_width=True)
            controls["auto_stream"] = st.toggle("Auto-Stream Simulation", value=False)
            controls["stream_interval"] = st.slider("Update Interval (s)", 0.3, 2.0, 0.7, 0.1)

        elif mode_choice == "Hardware Mode — ESP32 USB Serial":
            st.markdown("### ESP32 SERIAL INTERFACE")
            ports = ESP32SerialSource.list_available_ports()
            port_options = ports if ports else ["No serial ports detected"]
            selected_port = st.selectbox("Available OS Ports", port_options)
            custom_port = st.text_input("Or Enter Port Manually (e.g. COM9, COM3, /dev/ttyUSB0)", value="")
            target_port = custom_port.strip() if custom_port.strip() else (selected_port if ports else "")
            baudrate = st.selectbox("Baud Rate", [115200, 57600, 9600], index=0)

            c1, c2 = st.columns(2)
            if c1.button("Connect", use_container_width=True):
                ok, msg = st.session_state.serial_source.connect(target_port, baudrate=baudrate)
                st.session_state.last_hw_error = None if ok else msg
            if c2.button("Disconnect", use_container_width=True):
                st.session_state.serial_source.disconnect()
                st.session_state.last_hw_error = None

            controls["poll_hardware"] = st.button("Read Serial Frame", use_container_width=True)
            controls["auto_stream"] = st.toggle("Auto-Poll Serial", value=False)
            controls["stream_interval"] = st.slider("Poll Interval (s)", 0.3, 2.0, 0.6, 0.1)
            controls["enable_simulated_steering"] = False

        else:
            st.markdown("### ESP32 WI-FI HTTP INTERFACE")
            endpoint = st.text_input(
                "Telemetry JSON Endpoint",
                value=st.session_state.wifi_source.endpoint_url,
            )
            st.session_state.wifi_source.endpoint_url = endpoint.strip()
            controls["poll_hardware"] = st.button("Poll Wi-Fi Endpoint", use_container_width=True)
            controls["auto_stream"] = st.toggle("Auto-Poll Wi-Fi", value=False)
            controls["stream_interval"] = st.slider("Poll Interval (s)", 0.5, 3.0, 1.0, 0.1)
            controls["enable_simulated_steering"] = False

        st.divider()
        with st.expander("Decision Thresholds Config", expanded=False):
            crit_d = st.number_input("Critical Distance (cm)", 5.0, 60.0, st.session_state.thresholds.critical_distance_cm, 1.0)
            high_d = st.number_input("High Distance (cm)", 15.0, 120.0, st.session_state.thresholds.high_distance_cm, 5.0)
            mod_d = st.number_input("Moderate Distance (cm)", 40.0, 250.0, st.session_state.thresholds.moderate_distance_cm, 5.0)
            rapid_dc = st.number_input("Rapid Closing Delta (cm/step)", -60.0, -2.0, st.session_state.thresholds.rapid_approach_delta_cm, 1.0)
            v_high = st.number_input("Closing Speed High (cm/s)", 10.0, 200.0, st.session_state.thresholds.closing_velocity_high_cm_s, 5.0)
            v_crit = st.number_input("Closing Speed Critical (cm/s)", 20.0, 300.0, st.session_state.thresholds.closing_velocity_critical_cm_s, 5.0)
            ttc_crit = st.number_input("Critical TTC (s)", 0.2, 3.0, st.session_state.thresholds.critical_ttc_s, 0.1)
            ttc_high = st.number_input("High TTC (s)", 0.5, 5.0, st.session_state.thresholds.high_ttc_s, 0.1)
            min_ttc_v = st.number_input("Min Closing Speed for TTC (cm/s)", 0.5, 20.0, st.session_state.thresholds.min_closing_velocity_for_ttc_cm_s, 0.5)
            ir_crit = st.number_input("IR Critical Distance (cm)", 5.0, 60.0, st.session_state.thresholds.ir_critical_distance_cm, 1.0)

            b1, b2 = st.columns(2)
            if b1.button("Apply", use_container_width=True):
                candidate = DecisionThresholds(
                    critical_distance_cm=crit_d,
                    high_distance_cm=high_d,
                    moderate_distance_cm=mod_d,
                    rapid_approach_delta_cm=rapid_dc,
                    closing_velocity_high_cm_s=v_high,
                    closing_velocity_critical_cm_s=v_crit,
                    critical_ttc_s=ttc_crit,
                    high_ttc_s=ttc_high,
                    ir_critical_distance_cm=ir_crit,
                    min_closing_velocity_for_ttc_cm_s=min_ttc_v,
                )
                try:
                    candidate.validate()
                    st.session_state.thresholds = candidate
                    st.success("Thresholds updated.")
                except ValueError as exc:
                    st.error(str(exc))
            if b2.button("Defaults", use_container_width=True):
                st.session_state.thresholds = DecisionThresholds()
                st.rerun()

    return controls


# ---------------------------------------------------------------------------
# Telemetry Update Step
# ---------------------------------------------------------------------------
def process_telemetry_step(controls: dict, engine: CollisionDecisionEngine) -> ConnectivityStatus:
    mode_choice = controls["mode_choice"]

    if mode_choice == "Simulation Mode (Synthetic)":
        if controls.get("reset_stream"):
            st.session_state.sim_source.reset()
            st.session_state.telemetry_history = []
            st.session_state.event_log = []
            st.session_state.last_reading = None
            st.session_state.last_decision = None
            st.session_state.poll_stats["sim_attempts"] = 0
            st.session_state.poll_stats["sim_invalid"] = 0

        should_generate = (
            controls.get("step_once")
            or controls.get("auto_stream")
            or st.session_state.last_reading is None
            or st.session_state.last_reading.mode != OperatingMode.SIMULATION
        )
        if should_generate:
            st.session_state.poll_stats["sim_attempts"] += 1
            reading = st.session_state.sim_source.next_reading(
                scenario=controls["scenario"],
                manual_distance_cm=controls["manual_distance"],
                manual_ir_detected=controls["manual_ir"],
                manual_relative_velocity=controls["manual_velocity"],
                simulated_left_clear=bool(controls["sim_left_clear"]),
                simulated_right_clear=bool(controls["sim_right_clear"]),
            )
            decision = engine.evaluate(
                distance_cm=reading.distance_cm,
                ir_detected=reading.ir_detected,
                distance_change=reading.distance_change,
                relative_velocity=reading.relative_velocity,
                enable_simulated_steering=controls["enable_simulated_steering"],
                simulated_left_clear=reading.simulated_left_clear,
                simulated_right_clear=reading.simulated_right_clear,
            )
            append_telemetry_record(reading, decision)

        return st.session_state.sim_source.status(controls["scenario"])

    if mode_choice == "Hardware Mode — ESP32 USB Serial":
        serial_src: ESP32SerialSource = st.session_state.serial_source
        if controls.get("poll_hardware") or controls.get("auto_stream"):
            st.session_state.poll_stats["hw_attempts"] += 1
            reading, err = serial_src.read_reading()
            if reading is not None:
                st.session_state.last_hw_error = None
                decision = engine.evaluate(
                    distance_cm=reading.distance_cm,
                    ir_detected=reading.ir_detected,
                    distance_change=reading.distance_change,
                    relative_velocity=reading.relative_velocity,
                    ir_available=reading.ir_available,
                )
                append_telemetry_record(reading, decision)
            else:
                st.session_state.poll_stats["hw_invalid"] += 1
                st.session_state.last_hw_error = err
        return serial_src.status()

    # Hardware Mode — ESP32 Wi-Fi HTTP
    wifi_src: ESP32WiFiSource = st.session_state.wifi_source
    if controls.get("poll_hardware") or controls.get("auto_stream"):
        st.session_state.poll_stats["hw_attempts"] += 1
        reading, err = wifi_src.poll_reading()
        if reading is not None:
            st.session_state.last_hw_error = None
            decision = engine.evaluate(
                distance_cm=reading.distance_cm,
                ir_detected=reading.ir_detected,
                distance_change=reading.distance_change,
                relative_velocity=reading.relative_velocity,
                ir_available=reading.ir_available,
            )
            append_telemetry_record(reading, decision)
        else:
            st.session_state.poll_stats["hw_invalid"] += 1
            st.session_state.last_hw_error = err
    return wifi_src.status()


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def render_monitoring_tab(conn_status: ConnectivityStatus, thresholds: DecisionThresholds) -> None:
    if conn_status.is_simulated:
        st.markdown(
            '<div class="notice-box">'
            "<strong>SIMULATION MODE ACTIVE:</strong> Displaying clearly labelled synthetic sensor "
            "telemetry. No physical ESP32 hardware measurements are being claimed."
            "</div>",
            unsafe_allow_html=True,
        )
    elif not conn_status.connected:
        detail = st.session_state.last_hw_error or conn_status.detail
        st.markdown(
            f'<div class="hardware-warn-box">'
            f"<strong>{conn_status.status_text}:</strong> {detail}<br>"
            "Connect an ESP32 streaming JSON or CSV telemetry, or switch to Simulation Mode in the sidebar."
            "</div>",
            unsafe_allow_html=True,
        )

    reading: Optional[SensorReading] = st.session_state.last_reading
    decision: Optional[DecisionResult] = st.session_state.last_decision

    # Show current hardware-only guard: never render stale simulated values as hardware measurements
    if not conn_status.is_simulated and (reading is None or reading.is_simulated):
        st.info("Awaiting live hardware telemetry frame from ESP32...")
        return

    assert reading is not None and decision is not None
    risk_color = RISK_COLORS[decision.risk_level.value]
    ir_color = "#EF4444" if reading.ir_detected else "#10B981"
    action_color = (
        "#EF4444"
        if decision.action == VehicleAction.STOP
        else ("#F59E0B" if decision.action == VehicleAction.CAUTION else "#38BDF8")
    )
    if decision.is_directional_simulated:
        action_color = "#A855F7"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        render_metric_card(
            "Ultrasonic Distance",
            f"{reading.distance_cm:.1f} cm",
            f"Delta: {reading.distance_change:+.1f} cm/step",
            "#38BDF8",
        ),
        unsafe_allow_html=True,
    )
    if not reading.ir_available:
        ir_label = "UNAVAILABLE"
        ir_sub = "No physical IR sensor connected"
        ir_color = "#9CA3AF"
    else:
        ir_label = "DETECTED" if reading.ir_detected else "CLEAR"
        ir_sub = "Near-field optical channel"
        ir_color = "#EF4444" if reading.ir_detected else "#10B981"

    c2.markdown(
        render_metric_card(
            "IR Obstacle Sensor",
            ir_label,
            ir_sub,
            ir_color,
        ),
        unsafe_allow_html=True,
    )
    vel_text = f"{reading.relative_velocity:+.1f} cm/s" if reading.relative_velocity is not None else "N/A"
    ttc_text = decision.ttc_status
    c3.markdown(
        render_metric_card("Relative Velocity", vel_text, ttc_text, "#E5E7EB"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        render_metric_card(
            "Collision Risk",
            decision.risk_level.value,
            f"Risk Index: {decision.risk_index:.1f} / 100",
            risk_color,
        ),
        unsafe_allow_html=True,
    )
    action_label = (
        f"{decision.action.value}*" if decision.is_directional_simulated else decision.action.value
    )
    action_sub = (
        "SIMULATED directional evasion"
        if decision.is_directional_simulated
        else f"Baseline: {decision.baseline_action.value}"
    )
    c5.markdown(
        render_metric_card("Recommended Action", action_label, action_sub, action_color),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)

    # Chart + Decision Engine Explainability Panel
    col_chart, col_explain = st.columns([1.85, 1.0])
    with col_chart:
        wc1, wc2 = st.columns([1.4, 1.0])
        display_win = wc1.slider("Rolling Display Window (samples)", 15, 150, 40, 5, key="mon_window")
        show_med = wc2.checkbox("Overlay Median Filter (w=5)", value=True, key="mon_median")

        history_df = pd.DataFrame(st.session_state.telemetry_history)
        if not history_df.empty and not conn_status.is_simulated:
            history_df = history_df[history_df["is_simulated"] == False]
        st.plotly_chart(
            build_distance_history_chart(
                history_df,
                thresholds,
                conn_status.is_simulated,
                display_window=int(display_win),
                show_median_filter=bool(show_med),
            ),
            use_container_width=True,
        )

    with col_explain:
        st.markdown("#### Explainable Decision Trace")
        st.caption(f"Source: `{reading.source_label}` | Timestamp: `{reading.timestamp.strftime('%H:%M:%S UTC')}`")
        for idx, reason in enumerate(decision.reasons, start=1):
            st.markdown(f"- **Rule {idx}:** {reason}")
        if decision.risk_factors:
            factor_str = " | ".join(f"{k}: `{v:.1f}`" for k, v in decision.risk_factors.items())
            st.caption(f"Risk Index (`{decision.risk_index:.1f}/100`): {factor_str}")

        with st.expander("Threshold & Risk Mapping Reference", expanded=False):
            st.markdown(
                f"- **CRITICAL → `STOP`:** Distance `<= {thresholds.critical_distance_cm:.1f} cm`, "
                f"TTC `<= {thresholds.critical_ttc_s:.2f} s`, or close IR trigger (`<= {thresholds.ir_critical_distance_cm:.1f} cm`).\n"
                f"- **HIGH → `CAUTION`:** Distance `<= {thresholds.high_distance_cm:.1f} cm`, "
                f"TTC `<= {thresholds.high_ttc_s:.2f} s`, or rapid closing delta (`<= {thresholds.rapid_approach_delta_cm:.1f} cm`).\n"
                f"- **MODERATE → `CAUTION`:** Distance `<= {thresholds.moderate_distance_cm:.1f} cm`.\n"
                f"- **LOW → `GO STRAIGHT`:** Clear beyond `{thresholds.moderate_distance_cm:.1f} cm`.\n"
                f"- **TTC Floor:** Requires closing speed `>= {thresholds.min_closing_velocity_for_ttc_cm_s:.1f} cm/s`; otherwise `N/A`.\n"
                "- **Risk Index (0–100):** Additive score (`Proximity 0–45`, `Closing Velocity 0–25`, `TTC Urgency 0–20`, `IR 0–10`). "
                "A stationary ultrasonic-only obstacle at ~30 cm gives `HIGH` / `CAUTION` with Risk Index ~41/100."
            )

        st.divider()
        st.markdown("#### Synthetic ML Model Cross-Check (Advisory Only)")
        ml_results: ExperimentResults = st.session_state.ml_results
        rf_eval = ml_results.models["Random Forest"]
        ml_pred, ml_probs = predict_single_sample(
            rf_eval.pipeline,
            distance_cm=reading.distance_cm,
            ir_detected=reading.ir_detected,
            distance_change=reading.distance_change,
            relative_velocity=reading.relative_velocity,
            feature_columns=ml_results.feature_columns,
        )
        st.markdown(
            f"Random Forest (Trained on Synthetic Data): **`{ml_pred}`** "
            f"| Model Confidence: **`{max(ml_probs.values()):.1%}`**"
        )
        ir_ml_note = " Physical IR unavailable (ML input assumes ir_detected=0)." if not reading.ir_available else ""
        st.caption(
            "Trained exclusively on synthetic data. Model confidence reflects classifier score certainty, "
            "NOT real-world collision probability. The deterministic rule-based engine remains authoritative "
            f"for hardware decisions.{ir_ml_note}"
        )

    # Event Log
    st.markdown("#### Telemetry Event Log")
    log_col1, log_col2 = st.columns([3, 1])
    risk_filter = log_col1.multiselect(
        "Filter by Risk Level",
        options=RISK_ORDER,
        default=RISK_ORDER,
    )
    if log_col2.button("Clear Event Log", use_container_width=True):
        st.session_state.event_log = []
        st.rerun()

    if st.session_state.event_log:
        log_df = pd.DataFrame(st.session_state.event_log)
        filtered_df = log_df[log_df["Risk"].isin(risk_filter)]
        st.dataframe(filtered_df, use_container_width=True, height=230, hide_index=True)
    else:
        st.caption("No telemetry events recorded yet.")


def render_analytics_tab(conn_status: ConnectivityStatus, thresholds: DecisionThresholds) -> None:
    """Dedicated Intelligence & Analytics view computed in Python over session telemetry."""
    if conn_status.is_simulated:
        st.markdown(
            '<div class="notice-box">'
            "<strong>SIMULATION ANALYTICS SCOPE:</strong> Metrics, filtering, risk indices, and encounters "
            "below are computed over synthetic simulation telemetry."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="notice-box">'
            "<strong>HARDWARE ANALYTICS SCOPE:</strong> Computed strictly from real ESP32 ultrasonic frames "
            "received in this session (simulated readings excluded; forward-only single-axis sensing)."
            "</div>",
            unsafe_allow_html=True,
        )

    raw_history = [
        rec for rec in st.session_state.telemetry_history if rec.get("is_simulated") == conn_status.is_simulated
    ]
    poll_stats = st.session_state.poll_stats
    total_attempts = poll_stats["sim_attempts"] if conn_status.is_simulated else poll_stats["hw_attempts"]
    invalid_frames = poll_stats["sim_invalid"] if conn_status.is_simulated else poll_stats["hw_invalid"]

    if not raw_history:
        st.info(
            "No telemetry frames collected in the active mode yet. "
            "Step/stream Simulation or poll your connected ESP32 to populate Intelligence & Analytics."
        )
        return

    # Filter, display window & anomaly parameters
    with st.expander("Signal Filtering, Display Window & Encounter Settings", expanded=False):
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        analytics_win = p1.slider("Chart Window (samples)", 15, 200, 60, 5, key="an_window")
        ma_win = p2.slider("Moving Avg Window", 2, 15, 5, 1)
        med_win = p3.slider("Median Filter Window", 3, 15, 5, 2)
        spike_jump = p4.number_input("Anomaly Jump (cm)", 15.0, 120.0, 35.0, 5.0)
        enc_entry = p5.number_input("Encounter Entry (cm)", 40.0, 250.0, float(thresholds.moderate_distance_cm), 5.0)
        enc_exit = p6.number_input("Encounter Exit (cm)", 50.0, 280.0, float(thresholds.moderate_distance_cm) + 15.0, 5.0)

    series_df = compute_telemetry_series(
        raw_history,
        moving_avg_window=int(ma_win),
        median_window=int(med_win),
        spike_jump_cm=float(spike_jump),
        min_closing_velocity_cm_s=thresholds.min_closing_velocity_for_ttc_cm_s,
    )
    plot_series = series_df.tail(int(analytics_win)).copy()
    has_iso = "timestamp_iso" in plot_series.columns and plot_series["timestamp_iso"].notna().all()
    x_plot = pd.to_datetime(plot_series["timestamp_iso"], utc=True) if has_iso else plot_series["sample_idx"]
    x_title = "Time (UTC)" if has_iso else "Sample Index"
    x_cfg = dict(gridcolor="#1F2937", nticks=6, tickangle=0, automargin=True)
    if has_iso:
        x_cfg["tickformat"] = "%H:%M:%S"
    reliability = compute_sensor_reliability(
        series_df,
        total_attempts=max(total_attempts, len(series_df)),
        invalid_frames=invalid_frames,
    )
    hist_summary = summarize_historical_analytics(series_df)
    encounters = detect_obstacle_encounters(
        series_df,
        entry_distance_cm=float(enc_entry),
        exit_distance_cm=max(float(enc_entry), float(enc_exit)),
    )

    latest_decision: Optional[DecisionResult] = st.session_state.last_decision
    latest_reading: Optional[SensorReading] = st.session_state.last_reading

    # 1. Collision Risk Index (0-100) + Factor Breakdown
    st.markdown("#### Collision Risk Index (0–100) & Contributing Factors")
    ri_col1, ri_col2 = st.columns([1.0, 1.8])
    with ri_col1:
        if latest_decision is not None and latest_reading is not None and latest_reading.is_simulated == conn_status.is_simulated:
            cur_ri = latest_decision.risk_index
            cur_risk = latest_decision.risk_level.value
            factors = latest_decision.risk_factors
        else:
            cur_ri = float(series_df["risk_index"].dropna().iloc[-1]) if series_df["risk_index"].notna().any() else 0.0
            cur_risk = str(series_df["risk_level"].iloc[-1])
            factors = raw_history[-1].get("risk_factors") or {}

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=cur_ri,
                number={"font": {"size": 30, "color": "#F9FAFB"}},
                title={"text": f"Risk Index (0–100) · {cur_risk}", "font": {"size": 14, "color": "#9CA3AF"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#9CA3AF"},
                    "bar": {"color": RISK_COLORS.get(cur_risk, "#38BDF8")},
                    "bgcolor": "#0B0F14",
                    "steps": [
                        {"range": [0, 25], "color": "rgba(16, 185, 129, 0.18)"},
                        {"range": [25, 50], "color": "rgba(245, 158, 11, 0.18)"},
                        {"range": [50, 75], "color": "rgba(249, 115, 22, 0.18)"},
                        {"range": [75, 100], "color": "rgba(239, 68, 68, 0.22)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0B0F14",
            font=dict(color="#E5E7EB", family="Consolas, monospace"),
            margin=dict(l=32, r=32, t=50, b=16),
            height=250,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with ri_col2:
        if factors:
            fac_df = pd.DataFrame(
                [
                    {"Factor": k, "Contribution": v, "Max": m}
                    for k, m in [
                        ("Proximity", 45.0),
                        ("Closing Velocity", 25.0),
                        ("TTC Urgency", 20.0),
                        ("IR Confirmation", 10.0),
                    ]
                    for v in [float(factors.get(k, 0.0))]
                ]
            )
            fig_fac = px.bar(
                fac_df,
                x="Contribution",
                y="Factor",
                orientation="h",
                text="Contribution",
                title="Explainable Risk Index Factor Attribution",
            )
            fig_fac.update_traces(marker_color="#38BDF8", texttemplate="%{text:.1f} pts", textposition="outside")
            fig_fac.update_layout(**PLOTLY_LAYOUT, xaxis=dict(range=[0, 52]), height=250)
            st.plotly_chart(fig_fac, use_container_width=True)
        else:
            st.caption("Factor breakdown unavailable for legacy samples.")

    # 2. Raw vs Moving Average / Median Distance + Anomalies
    st.markdown("#### Raw vs. Moving-Average & Median-Filtered Distance")
    fig_filt = go.Figure()
    fig_filt.add_trace(
        go.Scatter(
            x=x_plot,
            y=plot_series["distance_cm"],
            mode="lines+markers",
            name="Raw Distance (cm)",
            line=dict(color="rgba(56, 189, 248, 0.45)", width=1.5),
            marker=dict(size=5, color="#38BDF8"),
        )
    )
    fig_filt.add_trace(
        go.Scatter(
            x=x_plot,
            y=plot_series["distance_ma"],
            mode="lines",
            name=f"Moving Avg (w={ma_win}, cm)",
            line=dict(color="#10B981", width=2.4),
        )
    )
    fig_filt.add_trace(
        go.Scatter(
            x=x_plot,
            y=plot_series["distance_median"],
            mode="lines",
            name=f"Median Filter (w={med_win}, cm)",
            line=dict(color="#F59E0B", width=2.2, dash="dash"),
        )
    )
    startup_pts = plot_series[plot_series["is_startup_transient"]]
    if not startup_pts.empty:
        sx = pd.to_datetime(startup_pts["timestamp_iso"], utc=True) if has_iso else startup_pts["sample_idx"]
        fig_filt.add_trace(
            go.Scatter(
                x=sx,
                y=startup_pts["distance_cm"],
                mode="markers",
                name="Startup Transient (Raw)",
                marker=dict(symbol="triangle-up", size=11, color="#F59E0B", line=dict(width=1.5, color="#0B0F14")),
            )
        )
    anomalies = plot_series[plot_series["is_anomaly"] & (~plot_series["is_startup_transient"])]
    if not anomalies.empty:
        ax = pd.to_datetime(anomalies["timestamp_iso"], utc=True) if has_iso else anomalies["sample_idx"]
        fig_filt.add_trace(
            go.Scatter(
                x=ax,
                y=anomalies["distance_cm"],
                mode="markers",
                name="Measurement Spike",
                marker=dict(symbol="x", size=11, color="#EF4444", line=dict(width=2)),
            )
        )
    fig_filt.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B0F14",
        font=dict(color="#E5E7EB", family="Consolas, monospace"),
        margin=dict(l=48, r=20, t=68, b=42),
        title=dict(text=f"Signal Smoothing & Anomaly Detection (Last {len(plot_series)} Samples)", y=0.96),
        xaxis_title=x_title,
        yaxis_title="Distance (cm)",
        xaxis=x_cfg,
        yaxis=dict(gridcolor="#1F2937"),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_filt, use_container_width=True)

    # 3. Relative Velocity + TTC & Risk Index Trends
    v_col, t_col = st.columns(2)
    with v_col:
        fig_vel = go.Figure()
        fig_vel.add_hline(y=0, line_dash="dot", line_color="#6B7280", annotation_text="0 (Closing < 0 | Receding > 0)")
        fig_vel.add_trace(
            go.Scatter(
                x=x_plot,
                y=plot_series["estimated_velocity_cm_s"],
                mode="lines+markers",
                name="Successive Velocity (cm/s)",
                line=dict(color="#A855F7", width=1.8),
                marker=dict(size=5),
            )
        )
        fig_vel.add_trace(
            go.Scatter(
                x=x_plot,
                y=plot_series["smoothed_velocity_cm_s"],
                mode="lines",
                name="Smoothed Velocity (cm/s)",
                line=dict(color="#38BDF8", width=2.4),
            )
        )
        fig_vel.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0B0F14",
            font=dict(color="#E5E7EB", family="Consolas, monospace"),
            margin=dict(l=48, r=20, t=64, b=42),
            title=dict(text="Successive-Reading Relative Velocity", y=0.96),
            xaxis_title=x_title,
            yaxis_title="Velocity (cm/s)",
            xaxis=x_cfg,
            yaxis=dict(gridcolor="#1F2937"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            height=350,
        )
        st.plotly_chart(fig_vel, use_container_width=True)

    with t_col:
        fig_ttc = go.Figure()
        ttc_valid = plot_series.dropna(subset=["time_to_collision_s"])
        if not ttc_valid.empty:
            tx = pd.to_datetime(ttc_valid["timestamp_iso"], utc=True) if has_iso else ttc_valid["sample_idx"]
            fig_ttc.add_trace(
                go.Scatter(
                    x=tx,
                    y=ttc_valid["time_to_collision_s"],
                    mode="lines+markers",
                    name="TTC (s)",
                    line=dict(color="#F97316", width=2.2),
                )
            )
        fig_ttc.add_hline(y=thresholds.critical_ttc_s, line_dash="dash", line_color="#EF4444", annotation_text="Critical TTC")
        fig_ttc.add_hline(y=thresholds.high_ttc_s, line_dash="dot", line_color="#F59E0B", annotation_text="High TTC")
        fig_ttc.add_trace(
            go.Scatter(
                x=x_plot,
                y=plot_series["risk_index"],
                mode="lines",
                name="Risk Index (0-100)",
                yaxis="y2",
                line=dict(color="#38BDF8", width=1.8, dash="dot"),
            )
        )
        fig_ttc.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0B0F14",
            font=dict(color="#E5E7EB", family="Consolas, monospace"),
            margin=dict(l=48, r=48, t=64, b=42),
            title=dict(text=f"TTC (Speed >= {thresholds.min_closing_velocity_for_ttc_cm_s:.1f} cm/s) & Risk Index", y=0.96),
            xaxis_title=x_title,
            xaxis=x_cfg,
            yaxis=dict(title="TTC (s)", gridcolor="#1F2937"),
            yaxis2=dict(title="Risk Index (0-100)", overlaying="y", side="right", range=[0, 105], showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            height=350,
        )
        st.plotly_chart(fig_ttc, use_container_width=True)

    # 4. Stopping-Distance Scenario Calculator (Explicit Assumptions)
    st.markdown("#### Stopping-Distance Scenario Calculator (Explicitly Assumed Kinematics)")
    st.caption(
        "Uses explicitly assumed ego vehicle speed, deceleration, and reaction time — NOT measured by the ESP32."
    )
    sc1, sc2, sc3 = st.columns(3)
    assumed_speed = sc1.slider("Assumed Vehicle Speed (km/h)", 2.0, 80.0, 20.0, 1.0)
    assumed_decel = sc2.slider("Assumed Braking Deceleration (m/s²)", 1.5, 9.0, 5.0, 0.5)
    reaction_t = sc3.slider("Assumed Reaction Time (s)", 0.1, 1.5, 0.4, 0.05)

    cur_dist_cm = float(series_df["distance_cm"].dropna().iloc[-1]) if series_df["distance_cm"].notna().any() else None
    stop_res = calculate_stopping_distance(
        assumed_speed_kmh=float(assumed_speed),
        assumed_decel_mps2=float(assumed_decel),
        reaction_time_s=float(reaction_t),
        current_distance_cm=cur_dist_cm,
    )
    st1, st2, st3, st4 = st.columns(4)
    st1.metric("Reaction Distance", f"{stop_res.reaction_distance_m:.2f} m")
    st2.metric("Braking Distance", f"{stop_res.braking_distance_m:.2f} m")
    st3.metric("Total Stopping Distance", f"{stop_res.total_stopping_distance_m:.2f} m", f"{stop_res.total_stopping_distance_cm:.0f} cm")
    if stop_res.clearance_margin_cm is not None:
        margin_label = "SAFE MARGIN" if stop_res.can_stop_safely else "INSUFFICIENT DISTANCE"
        st4.metric("Clearance Margin vs Latest Reading", f"{stop_res.clearance_margin_cm:+.1f} cm", margin_label)
    else:
        st4.metric("Clearance Margin", "N/A", "No distance reading")

    # 5. Sensor Reliability, Variance & Anomaly Statistics
    st.markdown("#### Sensor Reliability, Variance & Anomaly Statistics")
    r1, r2, r3, r4, r5, r6 = st.columns(6)
    r1.metric("Poll Attempts", f"{reliability.total_attempts}")
    r2.metric("Valid Readings", f"{reliability.valid_frames}", f"{reliability.valid_pct:.1f}%")
    r3.metric("Invalid / Timeouts", f"{reliability.invalid_frames}", f"{reliability.invalid_pct:.1f}%")
    r4.metric(
        "Raw Variance / Std",
        f"{reliability.distance_variance_cm2:.2f} cm²" if reliability.distance_variance_cm2 is not None else "N/A",
        f"Raw: {reliability.distance_std_cm:.2f} | Settled: {reliability.settled_distance_std_cm:.2f} cm"
        if reliability.distance_std_cm is not None and reliability.settled_distance_std_cm is not None
        else "",
    )
    r5.metric(
        "Residual Noise Std",
        f"{reliability.rolling_noise_std_cm:.2f} cm" if reliability.rolling_noise_std_cm is not None else "N/A",
        f"Startup Transients: {reliability.startup_transient_count}",
    )
    r6.metric(
        "Anomalies / Status",
        f"{reliability.anomaly_count} ({reliability.anomaly_pct:.1f}%)",
        reliability.reliability_label,
    )

    # 6. Obstacle Encounters & Historical Summary
    st.markdown("#### Obstacle Encounter Detection & Historical Session Summary")
    h1, h2, h3, h4, h5 = st.columns(5)
    h1.metric("Encounters Detected", f"{len(encounters)}")
    h2.metric(
        "Avg / Min Distance",
        f"{hist_summary.avg_distance_cm:.1f} cm" if hist_summary.avg_distance_cm is not None else "N/A",
        f"Min: {hist_summary.min_distance_cm:.1f} cm" if hist_summary.min_distance_cm is not None else "",
    )
    h3.metric(
        "Motion Share",
        f"{hist_summary.closing_pct:.0f}% Closing",
        f"Receding: {hist_summary.receding_pct:.0f}% | Static: {hist_summary.stationary_pct:.0f}%",
    )
    h4.metric(
        "Min / Median TTC",
        f"{hist_summary.min_ttc_s:.2f} s" if hist_summary.min_ttc_s is not None else "N/A",
        f"Median: {hist_summary.median_ttc_s:.2f} s" if hist_summary.median_ttc_s is not None else "",
    )
    h5.metric(
        "Avg / Peak Risk Index",
        f"{hist_summary.avg_risk_index:.1f}" if hist_summary.avg_risk_index is not None else "N/A",
        f"Peak: {hist_summary.max_risk_index:.1f}" if hist_summary.max_risk_index is not None else "",
    )

    e_col1, e_col2 = st.columns([1.6, 1.0])
    with e_col1:
        if encounters:
            enc_df = pd.DataFrame([e.__dict__ for e in encounters])
            st.dataframe(enc_df, use_container_width=True, height=230, hide_index=True)
        else:
            st.caption(f"No obstacle encounters detected below {enc_entry:.0f} cm.")
    with e_col2:
        risk_hist_df = pd.DataFrame(
            [{"Risk": k, "Count": hist_summary.risk_level_counts.get(k, 0)} for k in RISK_ORDER]
        )
        fig_rhist = px.bar(
            risk_hist_df,
            x="Risk",
            y="Count",
            color="Risk",
            color_discrete_map=RISK_COLORS,
            title="Session Risk Level Distribution",
        )
        fig_rhist.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=240)
        st.plotly_chart(fig_rhist, use_container_width=True)


def render_dataset_explorer_tab() -> None:
    st.markdown(f'<div class="notice-box">{SYNTHETIC_DATA_NOTICE}</div>', unsafe_allow_html=True)

    meta: DatasetMetadata = st.session_state.dataset_meta
    viz_df: pd.DataFrame = st.session_state.viz_sample_df
    pq_path = st.session_state.active_parquet_path

    with st.expander("Large-Scale Parquet Dataset Generator (100k – 5M Records)", expanded=False):
        g1, g2, g3, g4, g5 = st.columns([1.2, 1.0, 0.9, 1.0, 1.1])
        n_samples = g1.number_input(
            "Total Records",
            min_value=10_000,
            max_value=MAX_LARGE_DATASET_ROWS,
            value=DEFAULT_LARGE_DATASET_ROWS,
            step=250_000,
        )
        chunk_size = g2.selectbox("Chunk Size", [50_000, 100_000, 200_000], index=1)
        seed = g3.number_input("Seed", min_value=0, max_value=9999, value=42, step=1)
        missing_rate = g4.slider("Missing Rate", 0.0, 0.15, 0.02, 0.01)
        if g5.button("Generate Parquet", use_container_width=True):
            with st.spinner(f"Streaming {int(n_samples):,} synthetic records to Parquet..."):
                new_meta = save_synthetic_dataset_parquet(
                    output_path=DEFAULT_PARQUET_PATH,
                    n_samples=int(n_samples),
                    seed=int(seed),
                    chunk_size=int(chunk_size),
                    missing_rate=float(missing_rate),
                    thresholds=st.session_state.thresholds,
                    metadata_path=DEFAULT_METADATA_PATH,
                )
                st.session_state.active_parquet_path = DEFAULT_PARQUET_PATH
                st.session_state.dataset_meta = new_meta
                st.session_state.viz_sample_df = sample_parquet_dataset(
                    DEFAULT_PARQUET_PATH, sample_size=20_000, seed=int(seed)
                )
            st.success(
                f"Generated {new_meta.total_rows:,} rows in {new_meta.generation_time_s:.2f}s "
                f"({new_meta.parquet_size_mb:.2f} MB Parquet)."
            )
            st.rerun()

    # Exact Full-Dataset KPIs (computed during chunked generation, zero full load into Streamlit RAM)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Records", f"{meta.total_rows:,}")
    k2.metric("Columns / Features", meta.num_columns)
    k3.metric("Parquet Disk Size", f"{meta.parquet_size_mb:.2f} MB")
    k4.metric("Uncompressed RAM", f"{meta.uncompressed_memory_mb:.1f} MB")
    k5.metric("Unique Scenarios", f"{meta.unique_scenarios:,}")
    k6.metric("Gen Time", f"{meta.generation_time_s:.2f} s")

    # CSV Export (bounded browser download + full streaming export path option)
    ex1, ex2 = st.columns([1.4, 1.0])
    with ex1:
        st.caption(
            f"Active Parquet store: `{pq_path}` | Label methodology: {LABEL_METHODOLOGY_DOC}"
        )
    with ex2:
        sample_csv_bytes = viz_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            f"Download CSV Sample ({len(viz_df):,} rows)",
            data=sample_csv_bytes,
            file_name="cavis_synthetic_sample.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Paginated Data Preview (streams only requested page from Parquet)
    st.markdown("#### Paginated Dataset Preview")
    f1, f2, f3, f4 = st.columns([1.3, 1.5, 0.8, 0.8])
    risk_flt = f1.multiselect("Filter Risk Level", options=RISK_ORDER, default=[])
    scen_flt = f2.multiselect("Filter Scenario Type", options=list(SCENARIO_TYPES), default=[])
    page_size = f3.selectbox("Rows / Page", [25, 50, 100], index=0)
    page_num = f4.number_input("Page", min_value=1, value=1, step=1)

    preview_df, matched_total = read_parquet_page(
        pq_path,
        page=int(page_num),
        page_size=int(page_size),
        risk_filter=risk_flt,
        scenario_filter=scen_flt,
    )
    total_pages = max(1, (matched_total + int(page_size) - 1) // int(page_size))
    st.caption(f"Showing page `{int(page_num)}` of `{total_pages:,}` (`{matched_total:,}` matching rows).")
    st.dataframe(preview_df, use_container_width=True, height=270, hide_index=True)

    # Full-Dataset Missing Value & Feature Statistics
    col_miss, col_stat = st.columns([1.0, 1.35])
    with col_miss:
        st.markdown("#### Full-Dataset Missing Value Statistics")
        miss_rows = [
            {
                "column": col,
                "missing_count": meta.missing_counts.get(col, 0),
                "missing_pct": meta.missing_pcts.get(col, 0.0),
            }
            for col in meta.columns
        ]
        st.dataframe(pd.DataFrame(miss_rows), use_container_width=True, height=300, hide_index=True)

    with col_stat:
        st.markdown("#### Full-Dataset Numeric Feature Statistics")
        stat_df = pd.DataFrame(meta.numeric_summary).T
        st.dataframe(stat_df, use_container_width=True, height=300)

    # Full-Dataset Class & Scenario Distributions
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        cls_df = pd.DataFrame(meta.class_distribution)
        fig_cls = px.bar(
            cls_df,
            x="risk_level",
            y="count",
            text="percentage",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            title=f"Full-Dataset Class Distribution ({meta.total_rows:,} records)",
        )
        fig_cls.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_cls.update_layout(**PLOTLY_LAYOUT, showlegend=False, height=360)
        st.plotly_chart(fig_cls, use_container_width=True)

    with d_col2:
        scen_df = pd.DataFrame(meta.scenario_distribution)
        fig_scen = px.bar(
            scen_df,
            x="count",
            y="scenario_type",
            orientation="h",
            text="percentage",
            title=f"Full-Dataset Scenario Distribution ({meta.total_rows:,} records)",
        )
        fig_scen.update_traces(marker_color="#38BDF8", texttemplate="%{text}%", textposition="outside")
        fig_scen.update_layout(**PLOTLY_LAYOUT, height=360)
        st.plotly_chart(fig_scen, use_container_width=True)

    # Sampled Visualisations (Histograms + Correlation)
    st.markdown(
        f'<div class="notice-box">'
        f"<strong>VISUALISATION SAMPLE NOTICE:</strong> Feature histograms and correlation heatmap below "
        f"are rendered from <strong>{len(viz_df):,} sampled records</strong> out of "
        f"<strong>{meta.total_rows:,} total records</strong> to keep interactive browser memory bounded."
        f"</div>",
        unsafe_allow_html=True,
    )

    h_col, c_col = st.columns(2)
    with h_col:
        selected_feat = st.selectbox("Histogram Feature (Sampled)", list(NUMERIC_STAT_COLUMNS), index=0)
        fig_feat = px.histogram(
            viz_df,
            x=selected_feat,
            color="risk_level",
            category_orders={"risk_level": RISK_ORDER},
            color_discrete_map=RISK_COLORS,
            barmode="overlay",
            opacity=0.68,
            nbins=40,
            title=f"{selected_feat} Distribution (n={len(viz_df):,} sampled)",
        )
        fig_feat.update_layout(**PLOTLY_LAYOUT, height=360)
        st.plotly_chart(fig_feat, use_container_width=True)

    with c_col:
        corr = get_correlation_matrix(viz_df, columns=list(NUMERIC_STAT_COLUMNS))
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.index,
                colorscale="RdBu",
                zmin=-1,
                zmax=1,
                text=corr.values,
                texttemplate="%{text:.2f}",
                textfont=dict(size=10),
            )
        )
        fig_corr.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Correlation Heatmap (n={len(viz_df):,} sampled)",
            yaxis=dict(autorange="reversed"),
            height=410,
        )
        st.plotly_chart(fig_corr, use_container_width=True)


def render_ml_evaluation_tab() -> None:
    st.markdown(
        '<div class="notice-box">'
        "<strong>EXPERIMENTAL ML SCOPE:</strong> Models are trained on scenario-grouped subsets of "
        "synthetic telemetry using leakage-free scikit-learn <code>Pipeline</code> imputation fitted strictly "
        "on training scenarios (<code>0</code> scenario overlap with test). Larger synthetic datasets do NOT "
        "establish real-world vehicle generalisation."
        "</div>",
        unsafe_allow_html=True,
    )

    meta: DatasetMetadata = st.session_state.dataset_meta
    pq_path = st.session_state.active_parquet_path
    subset_options = [s for s in TRAINING_SUBSET_SIZES if s <= meta.total_rows]
    if not subset_options:
        subset_options = [min(10_000, meta.total_rows)]
    if meta.total_rows >= 1_000_000:
        subset_options.append(1_000_000)

    with st.form("ml_training_form"):
        p1, p2, p3, p4, p5, p6 = st.columns([1.1, 1.3, 0.9, 0.8, 0.9, 0.9])
        subset_size = p1.selectbox("Training Subset Size", subset_options, index=min(1, len(subset_options) - 1))
        feat_mode = p2.selectbox(
            "Feature Set",
            ["Extended Sensor Features (6)", "Core Live Telemetry (4)"],
            index=0,
        )
        test_size = p3.slider("Test Split", 0.15, 0.35, 0.20, 0.05)
        seed = p4.number_input("Seed", 0, 9999, 42, 1)
        dt_depth = p5.slider("DT max_depth", 2, 15, 6, 1)
        rf_trees = p6.slider("RF n_estimators", 50, 200, 100, 25)
        run_train = st.form_submit_button("Train & Evaluate Models (Scenario-Grouped)", use_container_width=True)

    if run_train:
        chosen_cols = (
            EXTENDED_ML_FEATURE_COLUMNS
            if feat_mode.startswith("Extended")
            else FEATURE_COLUMNS
        )
        needed = list(dict.fromkeys(["scenario_id"] + chosen_cols + ["risk_level"]))
        with st.spinner(f"Loading scenario-grouped subset (~{subset_size:,} rows) & training models..."):
            sub_df = sample_scenario_grouped_subset(
                parquet_path=pq_path,
                target_rows=int(subset_size),
                seed=int(seed),
                columns=needed,
            )
            st.session_state.ml_results = train_and_evaluate_models(
                df=sub_df,
                test_size=float(test_size),
                random_state=int(seed),
                dt_max_depth=int(dt_depth),
                rf_n_estimators=int(rf_trees),
                rf_max_depth=8,
                feature_columns=chosen_cols,
                use_group_split=True,
            )

    res: ExperimentResults = st.session_state.ml_results
    st.caption(
        f"Subset: `{res.dataset_rows:,}` rows | Split: `{res.split_strategy}` | "
        f"Train: `{res.train_rows:,}` ({res.unique_train_scenarios} scenarios) | "
        f"Test: `{res.test_rows:,}` ({res.unique_test_scenarios} scenarios) | "
        f"Scenario Overlap: `{res.overlap_scenarios}`"
    )

    # Model Comparison Table + Charts
    st.markdown("#### Model Comparison (Performance, Training Time & Inference Latency)")
    st.dataframe(res.comparison_df, use_container_width=True, hide_index=True)

    c_tbl, c_bar = st.columns([1.05, 1.0])
    with c_tbl:
        score_cols = ["Model", "Accuracy", "Precision (Weighted)", "Recall (Weighted)", "F1-Score (Weighted)", "F1-Score (Macro)"]
        melted = res.comparison_df[score_cols].melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_cmp = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_map={"Decision Tree": "#F59E0B", "Random Forest": "#38BDF8"},
            title="Decision Tree vs Random Forest Quality Metrics",
        )
        fig_cmp.update_layout(**PLOTLY_LAYOUT, yaxis=dict(range=[0, 1.08]), height=360)
        st.plotly_chart(fig_cmp, use_container_width=True)

    with c_bar:
        imp_frames = []
        for m_name, m_eval in res.models.items():
            tmp = m_eval.feature_importances.copy()
            tmp["Model"] = m_name
            imp_frames.append(tmp)
        imp_df = pd.concat(imp_frames, ignore_index=True)
        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            color="Model",
            orientation="h",
            barmode="group",
            color_discrete_map={"Decision Tree": "#F59E0B", "Random Forest": "#38BDF8"},
            title="Gini Feature Importances",
        )
        fig_imp.update_layout(**PLOTLY_LAYOUT, height=360)
        st.plotly_chart(fig_imp, use_container_width=True)

    # Confusion Matrices
    cm1, cm2 = st.columns(2)
    with cm1:
        st.plotly_chart(
            build_confusion_matrix_figure(res.models["Decision Tree"].confusion_matrix, "Decision Tree"),
            use_container_width=True,
        )
    with cm2:
        st.plotly_chart(
            build_confusion_matrix_figure(res.models["Random Forest"].confusion_matrix, "Random Forest"),
            use_container_width=True,
        )

    # Classification Reports
    r1, r2 = st.columns(2)
    for col, model_name in [(r1, "Decision Tree"), (r2, "Random Forest")]:
        with col:
            st.markdown(f"#### Classification Report — {model_name}")
            rep_df = pd.DataFrame(res.models[model_name].classification_report_dict).T.round(4)
            st.dataframe(rep_df, use_container_width=True)

    # Multi-Size Scaling Benchmark
    with st.expander("Multi-Subset Scaling Benchmark (10k → 500k)", expanded=False):
        bench_sizes = st.multiselect(
            "Select Subset Sizes to Benchmark",
            options=[s for s in TRAINING_SUBSET_SIZES if s <= meta.total_rows],
            default=[s for s in [10_000, 50_000, 100_000] if s <= meta.total_rows],
        )
        if st.button("Run Scaling Benchmark", use_container_width=True) and bench_sizes:
            with st.spinner("Running scenario-grouped scaling benchmark..."):
                st.session_state.scaling_benchmark_df = run_scaling_benchmark(
                    parquet_path=pq_path,
                    subset_sizes=sorted(bench_sizes),
                    feature_columns=EXTENDED_ML_FEATURE_COLUMNS,
                    random_state=int(seed),
                )
        if st.session_state.scaling_benchmark_df is not None:
            bdf = st.session_state.scaling_benchmark_df
            st.dataframe(bdf, use_container_width=True, hide_index=True)
            b1, b2 = st.columns(2)
            with b1:
                fig_t = px.line(
                    bdf,
                    x="Actual Rows",
                    y="Train Time (s)",
                    color="Model",
                    markers=True,
                    color_discrete_map={"Decision Tree": "#F59E0B", "Random Forest": "#38BDF8"},
                    title="Training Time vs Subset Size",
                )
                fig_t.update_layout(**PLOTLY_LAYOUT, height=320)
                st.plotly_chart(fig_t, use_container_width=True)
            with b2:
                fig_f1 = px.line(
                    bdf,
                    x="Actual Rows",
                    y="F1-Score (Macro)",
                    color="Model",
                    markers=True,
                    color_discrete_map={"Decision Tree": "#F59E0B", "Random Forest": "#38BDF8"},
                    title="Macro F1 vs Subset Size",
                )
                fig_f1.update_layout(**PLOTLY_LAYOUT, height=320)
                st.plotly_chart(fig_f1, use_container_width=True)


def render_architecture_tab() -> None:
    st.markdown("#### Prototype Capability Matrix (Transparency & Verification)")
    matrix_df = pd.DataFrame(
        [
            {"Module": "Dashboard Telemetry UI", "Status": "Implemented & Tested", "Source": "Simulated stream / Ready for ESP32"},
            {"Module": "Collision Decision Engine", "Status": "Implemented & Tested", "Source": "Deterministic rule + TTC logic"},
            {"Module": "Directional Evasion (GO LEFT / RIGHT)", "Status": "Simulated Only", "Source": "Pending physical lateral sensors"},
            {"Module": "Large-Scale Synthetic Parquet Generator", "Status": "Implemented & Tested", "Source": "Chunked 2M–5M synthetic sequences"},
            {"Module": "Dataset Explorer (Paginated + Sampled)", "Status": "Implemented & Tested", "Source": "Streaming Parquet metadata & sampling"},
            {"Module": "ML Training (DT & RF, Scenario-Grouped)", "Status": "Implemented & Tested", "Source": "Synthetic features & labels only"},
            {"Module": "ESP32 USB Serial Receiver", "Status": "Ready for Bench Verification", "Source": "COM9 @ 115200 baud JSON (Pending live dashboard run)"},
            {"Module": "ESP32 Wi-Fi HTTP Client", "Status": "Ready for Bench Verification", "Source": "AP http://192.168.4.1/telemetry (Pending live dashboard run)"},
        ]
    )
    st.dataframe(matrix_df, use_container_width=True, hide_index=True)

    st.markdown("#### ESP32 Hardware Integration Contract (HC-SR04 Ultrasonic)")
    st.markdown(
        "Firmware: `firmware/cavis_esp32_hcsr04/cavis_esp32_hcsr04.ino` (`TRIG: GPIO 5`, `ECHO: GPIO 18` via voltage divider). "
        "Transmits identical newline-delimited JSON over **USB Serial (`115200` baud)** and **Wi-Fi SoftAP HTTP (`GET http://192.168.4.1/telemetry`)**:"
    )
    st.code(
        '{"distance_cm":42.5,"ir_detected":false,"ir_available":false,"timestamp":123456}\n'
        "# Note: ir_available=false explicitly marks IR as unavailable until physical IR hardware is attached.",
        language="json",
    )


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    controls = render_sidebar()

    engine = CollisionDecisionEngine(thresholds=st.session_state.thresholds)
    conn_status = process_telemetry_step(controls, engine)

    # Top Header Banner
    badge_bg = "#1E3A5F" if conn_status.is_simulated else ("#064E3B" if conn_status.connected else "#7F1D1D")
    badge_fg = "#7DD3FC" if conn_status.is_simulated else ("#6EE7B7" if conn_status.connected else "#FCA5A5")

    st.markdown(
        f"""
        <div class="cavis-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div class="cavis-title">CAVIS // COLLISION AVOIDANCE VEHICLE INTELLIGENCE SYSTEM</div>
                    <div class="cavis-subtitle">
                        Sensor Telemetry, Explainable Risk Engine, Synthetic Dataset Explorer & ML Experimentation
                    </div>
                </div>
                <div>
                    <span class="status-pill" style="background:{badge_bg}; color:{badge_fg}; border:1px solid {badge_fg};">
                        {conn_status.status_text}
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_monitor, tab_analytics, tab_explorer, tab_ml, tab_hw = st.tabs(
        [
            "1. Live Monitoring & Decision Engine",
            "2. Intelligence & Analytics",
            "3. Dataset Explorer",
            "4. ML Training & Evaluation",
            "5. Hardware Integration & Status",
        ]
    )

    with tab_monitor:
        render_monitoring_tab(conn_status, st.session_state.thresholds)
    with tab_analytics:
        render_analytics_tab(conn_status, st.session_state.thresholds)
    with tab_explorer:
        render_dataset_explorer_tab()
    with tab_ml:
        render_ml_evaluation_tab()
    with tab_hw:
        render_architecture_tab()

    if controls.get("auto_stream"):
        time.sleep(float(controls.get("stream_interval", 0.7)))
        st.rerun()


if __name__ == "__main__":
    main()
