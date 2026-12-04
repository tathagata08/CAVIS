# CAVIS — Collision Avoidance Vehicle Intelligence System

CAVIS is a fourth-year engineering software prototype for forward collision monitoring, explainable risk assessment, large-scale synthetic telemetry dataset exploration (2M–5M records in Apache Parquet), and reproducible machine learning experimentation, designed for future integration with an ESP32 hardware prototype.

## Project Structure

```text
CAVIS/
├── app.py                                   # Dark automotive-grade Streamlit dashboard
├── pyproject.toml                           # Pytest configuration
├── requirements.txt                         # Python dependencies
├── README.md                                # Documentation & execution guide
├── .streamlit/
│   └── config.toml                          # Dark engineering theme configuration
├── cavis/
│   ├── __init__.py
│   ├── config.py                            # Thresholds, enums, sensor bounds, large-scale constants
│   ├── decision_engine.py                   # Explainable threshold-configurable collision engine
│   ├── sensors.py                           # Simulation stream + ESP32 USB Serial & Wi-Fi clients
│   ├── dataset.py                           # Chunked 2M–5M synthetic Parquet generator & streaming EDA
│   └── ml_pipeline.py                       # Scenario-grouped, leakage-free DT & RF pipelines + benchmarks
├── data/
│   ├── cavis_synthetic_2m.parquet           # 2,000,000-row Apache Parquet synthetic dataset
│   ├── cavis_synthetic_2m_metadata.json     # Exact streaming metadata & statistics sidecar
│   └── cavis_synthetic_sample_25k.csv       # 25,000-row CSV interoperability export
├── notebooks/
│   └── CAVIS_ML_Experiments.ipynb           # Large-scale ML experimentation & scaling benchmark notebook
└── tests/
    ├── test_app_smoke.py
    ├── test_dataset.py
    ├── test_decision_engine.py
    ├── test_ml_pipeline.py
    └── test_sensors.py
```

## Installation

1. Ensure Python 3.10+ (tested on Python 3.13.9) is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Large-Scale Synthetic Dataset Architecture

- **Configurable Scale:** Defaults to **2,000,000** records (`DEFAULT_LARGE_DATASET_ROWS`), configurable up to **5,000,000** records (`MAX_LARGE_DATASET_ROWS`) using chunked streaming (`pyarrow.parquet.ParquetWriter`) so memory remains bounded.
- **10 Diverse Temporal Scenarios:** Stationary obstacles, approaching obstacles, receding obstacles, moving obstacles, sudden appearance/cut-in, noisy sensor measurements, IR detection inconsistencies, missing sensor readings, varied distance distributions, and varied velocity regimes — organized into temporally structured sequences with unique `scenario_id`s and UTC `timestamp`s.
- **Schema (`12` columns):** `timestamp`, `scenario_id`, `scenario_type`, `obstacle_type`, `distance_cm`, `ir_detected`, `distance_change`, `relative_velocity`, `time_to_collision_s` (nullable when not closing or unavailable), `sensor_noise`, `risk_level`, `recommended_action`.
- **Streamlit Efficiency:** The dashboard never loads millions of rows into RAM. It reads exact statistics from the Parquet metadata sidecar, uses streaming row-group pagination for data previews, and samples `20,000` records for visualisations (explicitly labelled in the UI).

### Synthetic Label Methodology & ML Scope

`risk_level` labels are generated from latent (pre-noise) kinematic trajectories and obstacle proximity rules with boundary ambiguity, while observed features contain ultrasonic jitter, IR optical misses/false triggers, and sensor dropouts. This keeps the noisy ML classification benchmark distinct from the live deterministic rule-based `CollisionDecisionEngine`. Neither synthetic labels nor larger synthetic dataset sizes establish real-world vehicle collision generalisation.

## Running the Project

### 1. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Tabs included:
1. **Live Monitoring & Decision Engine:** Real-time ultrasonic distance chart, IR status, relative velocity, TTC, explainable rule trace, event log, Simulation Mode, and ESP32 Hardware Mode.
2. **Dataset Explorer:** Chunked Parquet generator (up to 5M records), exact full-dataset KPIs/distributions/missingness, paginated preview, sampled histograms & correlation heatmap, and CSV export.
3. **ML Training & Evaluation:** Scenario-grouped splits (`scenario_id` overlap `0`) across configurable subset sizes (`10,000` to `500,000`), training/prediction timing, accuracy/precision/recall/F1/Macro F1, confusion matrices, feature importances, and scaling benchmarks.
4. **Hardware Integration & Status:** Capability matrix and ESP32 JSON/CSV payload specification.

### 2. Generate the 2M-Record Parquet Dataset via Python
```python
from cavis.dataset import save_synthetic_dataset_parquet
meta = save_synthetic_dataset_parquet(n_samples=2_000_000, seed=42, chunk_size=100_000)
print(meta.total_rows, meta.parquet_size_mb, meta.generation_time_s)
```

### 3. Run the Jupyter Notebook
```bash
jupyter notebook notebooks/CAVIS_ML_Experiments.ipynb
```

### 4. Run Automated Tests
```bash
pytest -v
```

## Simulation vs. ESP32 Hardware Integration

- **Simulation Mode:** Clearly labelled `SIMULATION ACTIVE (SYNTHETIC DATA)`.
- **Directional Actions (`GO LEFT` / `GO RIGHT`):** Remain simulated unless physical lateral sensors are added.
- **ESP32 Hardware Mode:** Supports USB Serial (`pyserial`, `115200` baud, e.g. `COM9`) and Wi-Fi SoftAP HTTP (`GET http://192.168.4.1/telemetry`). Reports `HARDWARE CONNECTED` only after valid telemetry arrives, never substitutes simulated readings for hardware telemetry, and marks IR as `UNAVAILABLE` when `ir_available: false`.

### ESP32 HC-SR04 Firmware

Firmware sketch: `firmware/cavis_esp32_hcsr04/cavis_esp32_hcsr04.ino`

- **Board:** ESP32 Dev Module
- **Wiring:** `TRIG -> GPIO 5`, `ECHO -> GPIO 18` (through resistor voltage divider to 3.3V)
- **Baud Rate:** `115200`
- **Wi-Fi SoftAP:** SSID `CAVIS-ESP32`, Password `cavis1234`, Endpoint `http://192.168.4.1/telemetry`
- **Payload Schema:**
  ```json
  {"distance_cm":42.50,"ir_detected":false,"ir_available":false,"timestamp":123456}
  ```
