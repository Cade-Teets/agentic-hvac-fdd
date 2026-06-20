# Forecast Pipeline: Chronos-2 to Diagnostic UI

This document covers the end-to-end setup and execution of the forecast pipeline,
which uses Chronos-2 to predict 7-day RTU sensor trajectories, runs fault classification
on the predictions, generates AI diagnostic reports, and displays results in a Streamlit interface.

---

## Overview

The forecast pipeline consists of four sequential steps:

```
ok_preprocessed/Qx/          (forecast-ready BMS data, zero NaN)
  → chronos2-forecast.py     → forecast/Qx/           (_forecast.csv)
  → generic_staging_model_v2.py → forecast_processed/ (_forecast_processed.csv)
  → version2.py              → trigger_events/         (_summary.json)
  → demo_agent.py            → LLM_output/             (_forecast_diagnostic_report.txt)
  → display.py               (Streamlit UI)
```

All steps are orchestrated by `run_forecast.py` and share a single config file.

---

## Prerequisites

### 1. Python dependencies

```bash
pip install torch
pip install chronos-forecasting
pip install catboost
pip install streamlit
pip install pandas pyyaml scikit-learn
```

To verify GPU availability (Chronos-2 runs on CPU if unavailable, but will be slower):

```bash
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
```

### 2. AWS credentials

The diagnostic agent calls AWS Bedrock. Make sure you are logged in before running:

```bash
python run_pipeline.py --step login
```

Credentials are valid for 12 hours.

### 3. Forecast-ready data

The forecast pipeline requires a curated subset of BMS data with zero NaN values.
This folder must be present in S3 and synced locally before running:

```
S3_Staging/data/processed/forecast_ready/
  Q1/BMS_RTU_O01_processed.csv
  Q1/BMS_RTU_O05_processed.csv
  ...
  Q2/...
  Q3/...
  Q4/...
```

Only Office RTU-quarter combinations confirmed to have zero missing values are included.
The full list is defined in `BMS_RTU_DataQuality.xlsx` (green/OK cells, Office RTUs only).

To sync from S3:

```bash
python run_pipeline.py --step sync --config configs/sync.yaml
```

---

## Configuration

All pipeline settings are defined in `configs/run_forecast.yaml`.

Key fields to verify before running:

```yaml
forecasting:
  input_dir: "S3_Staging/data/processed/forecast_ready"
  output_dir: "S3_Staging/data/forecast"
  quarters:
    - Q1
    - Q3                    # Comment out quarters you don't need

data_routing:
  base_features_data_path: "S3_Staging/data/forecast"
  advanced_features_output_dir: "S3_Staging/data/forecast_processed"

transform_settings:
  reference_data_dir: "S3_Staging/data/processed/forecast_ready"

Fault_Detection_routing:
  model_input_data_path: "Fault_Detection_Models/models/generic_staging/staging_model_v1.cbm"
  processed_data_path: "S3_Staging/data/forecast_processed"
  model_output_dir: "S3_Staging/trigger_events"

final_preprocessing_settings:
  mode: "forecast"
  data_type: "forecast"
```

---

## Running the Pipeline

### Full pipeline (all four steps)

```bash
python run_forecast.py --config configs/run_forecast.yaml
```

### Individual steps

Run steps individually for debugging or re-running a single stage:

```bash
# Step 1: Chronos-2 inference (generates _forecast.csv per RTU)
python run_forecast.py --step forecast --config configs/run_forecast.yaml

# Step 2: Feature engineering (generates _forecast_processed.csv)
python run_forecast.py --step features --config configs/run_forecast.yaml

# Step 3: CatBoost fault classification (generates _summary.json per RTU)
python run_forecast.py --step classify --config configs/run_forecast.yaml

# Step 4: AI diagnostic agent (generates _forecast_diagnostic_report.txt per event)
python run_forecast.py --step agent --config configs/run_forecast.yaml
```

### Development tip: test with a single RTU first

On CPU-only environments, Chronos-2 is slow. Before running the full batch,
test with a single quarter and a single RTU:

1. In `run_forecast.yaml`, set `quarters: [Q1]`
2. Temporarily move all files except one out of `forecast_ready/Q1/`
3. Confirm the full pipeline completes without errors
4. Restore the full file set and run the complete batch

---

## Output Files

| Step | Output location | File format |
|------|----------------|-------------|
| Chronos-2 forecast | `S3_Staging/data/forecast/Qx/` | `BMS_RTU_{id}_forecast.csv` |
| Feature engineering | `S3_Staging/data/forecast_processed/` | `forecast_features_processed.csv` |
| CatBoost classification | `S3_Staging/trigger_events/` | `{rtu_id}_summary.json` |
| AI diagnostic reports | `S3_Staging/LLM_output/` | `{rtu_id}_{event_id}_forecast_diagnostic_report.txt` |

---

## Viewing Results in the UI

Once the pipeline has completed and diagnostic reports are present in `S3_Staging/LLM_output/`,
launch the Streamlit interface:

```bash
streamlit run display.py -- --mode forecast
```

The interface will open at `http://localhost:8501`.

### Interface overview

**Dashboard view**
Shows all forecast fault events across all RTUs, sorted by severity (Critical first).
Use the RTU filter dropdown to narrow results to a specific unit.

**Detail view**
Click "View details" on any event card to see the full AI diagnostic report,
displayed in three labeled sections:

- **DETECTION** — what the model flagged and why
- **DIAGNOSIS** — the agent's interpretation of the fault pattern
- **RECOMMENDED ACTION** — specific steps for the maintenance technician

### Switching between BMS historical and forecast results

The same `display.py` serves both pipeline outputs. Use the `--mode` flag to switch:

```bash
# Forecast results (next 7 days)
streamlit run display.py -- --mode forecast

# BMS historical results
streamlit run display.py -- --mode bms
```

---

## Known Limitations

**Future covariates use observed values.**
The forecast pipeline uses actual observed values for `outside_air_temp`, `outside_humidity`,
`stage_1_active`, and `stage_2_active` as future covariates, rather than independently
predicted future values. This means the pipeline cannot be used for genuine future prediction
without a separate source for these covariate values. This is a known proof-of-concept limitation.

**CPU-only environments are slow.**
Chronos-2 inference on CPU takes significantly longer than on GPU. For batch runs across
all RTU-quarter combinations, a GPU instance (AWS `ml.g4dn.2xlarge` or equivalent) is recommended.

**Q4 has very limited Office RTU coverage.**
Only 6 Office RTUs have clean Q4 data (O25, O26, O27, O28, O37, O40). This is a data quality
constraint, not a pipeline limitation.

**Severity inference is heuristic.**
The UI infers event severity from keyword matching in the DETECTION section of the diagnostic report.
This is a proof-of-concept approach; a production system would derive severity directly from
the CatBoost confidence score.
