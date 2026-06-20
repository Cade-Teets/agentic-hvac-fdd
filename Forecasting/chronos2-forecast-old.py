# =============================================================================
# chronos2-forecast.py
# Chronos-2 Multivariate Forecasting Pipeline with Future Covariates
# =============================================================================
# Requirements: pip install 'chronos-forecasting>=2.0' pandas numpy torch
# =============================================================================

import pandas as pd
import numpy as np
import torch
from chronos import Chronos2Pipeline

# =============================================================================
# CONFIG
# =============================================================================

FILE_PATH = 'BMS_RTU_O25_Q1_processed.csv'               # <-- fill in your CSV path

FORECAST_START_DATE = '2024-02-17'
CONTEXT_LENGTH    = 720   # 30 days x 24 hrs
PREDICTION_LENGTH = 168   # 7 days  x 24 hrs

TARGET_FEATURES = [
    'zone_temp',
    'supply_air_temp',
    'mixed_air_temp',
]

# Future covariates: outside_air_temp and outside_humidity are continuous
# environmental variables sourceable from a weather forecast API in live deployment.
# KNOWN LIMITATION: observed values used as placeholders in this proof-of-concept.
FUTURE_COVARIATES = [
    'outside_air_temp',
    'outside_humidity',
    'outdoor_enthalpy',
]

# Passthrough: boolean operational states not knowable in real deployment.
# Observed values used as placeholders.
PASSTHROUGH_COLS = [
    'is_cooling',
    'stage_1_active',
    'stage_2_active',
]

OUTPUT_COLS = [
    'datetime',
    'zone_temp',
    'outside_air_temp',
    'supply_air_temp',
    'mixed_air_temp',
    'outside_humidity',
    'outdoor_enthalpy',
    'is_cooling',
    'stage_1_active',
    'stage_2_active',
]

# =============================================================================
# STEP 1: LOAD DATA
# =============================================================================

df = pd.read_csv(FILE_PATH, parse_dates=['datetime'])
df['datetime'] = pd.to_datetime(df['datetime'], utc=True).dt.tz_convert(None)
df = df.sort_values('datetime').reset_index(drop=True)

print(f'Loaded {len(df)} rows: {df["datetime"].min()} -> {df["datetime"].max()}')

# =============================================================================
# STEP 2: SLICE CONTEXT AND PREDICTION WINDOWS
# =============================================================================

forecast_start = pd.Timestamp(FORECAST_START_DATE)
context_start  = forecast_start - pd.Timedelta(hours=CONTEXT_LENGTH)
pred_end       = forecast_start + pd.Timedelta(hours=PREDICTION_LENGTH)

context_df = df[
    (df['datetime'] >= context_start) &
    (df['datetime'] <  forecast_start)
].copy()

pred_df = df[
    (df['datetime'] >= forecast_start) &
    (df['datetime'] <  pred_end)
].copy()

print(f'Context:    {len(context_df)} rows  [{context_df["datetime"].min()} -> {context_df["datetime"].max()}]')
print(f'Prediction: {len(pred_df)} rows  [{pred_df["datetime"].min()} -> {pred_df["datetime"].max()}]')

assert len(context_df) == CONTEXT_LENGTH, (
    f'Context window has {len(context_df)} rows, expected {CONTEXT_LENGTH}.'
)
assert len(pred_df) == PREDICTION_LENGTH, (
    f'Prediction window has {len(pred_df)} rows, expected {PREDICTION_LENGTH}.'
)

# =============================================================================
# STEP 3: BUILD CHRONOS-2 INPUT (wide-format, verified against source code)
# =============================================================================
# From df_utils.py validate_df_inputs():
#   - future_df columns must all exist in df (context) columns
#   - future_df must NOT contain target columns
#   - Both df and future_df use same wide-format schema:
#     timestamp | item_id | target_cols... | covariate_cols...
#
# context_input: timestamp | item_id | zone_temp | supply_air_temp |
#                mixed_air_temp | outdoor_enthalpy | outside_air_temp | outside_humidity
#
# future_input:  timestamp | item_id | outside_air_temp | outside_humidity
#                (targets dropped, covariates only)

ALL_COLS = TARGET_FEATURES + FUTURE_COVARIATES

# Wide-format context
context_input = context_df[['datetime'] + ALL_COLS].rename(
    columns={'datetime': 'timestamp'}
).copy()
context_input['item_id'] = 'O25'

# Wide-format future: same columns as context minus target columns
future_input = pred_df[['datetime'] + FUTURE_COVARIATES].rename(
    columns={'datetime': 'timestamp'}
).copy()
future_input['item_id'] = 'O25'

print(f'\ncontext_input columns: {list(context_input.columns)}')
print(f'future_input columns:  {list(future_input.columns)}')

# Verify: all future_input columns exist in context_input
extra = [c for c in future_input.columns if c not in context_input.columns]
assert not extra, f'future_input has columns not in context_input: {extra}'

# Verify: no target columns in future_input
targets_in_future = [c for c in future_input.columns if c in TARGET_FEATURES]
assert not targets_in_future, f'future_input still contains target columns: {targets_in_future}'

print('Input validation passed.')

# =============================================================================
# STEP 4: LOAD MODEL AND PREDICT
# =============================================================================

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'\nLoading Chronos-2 Base on {device} ...')

pipeline = Chronos2Pipeline.from_pretrained(
    'amazon/chronos-2',
    device_map=device,
)
print('Model loaded.')

print('Running forecast...')
forecast_df = pipeline.predict_df(
    context_input,
    future_df=future_input,
    prediction_length=PREDICTION_LENGTH,
    quantile_levels=[0.1, 0.5, 0.9],
    id_column='item_id',
    timestamp_column='timestamp',
    target=TARGET_FEATURES,
)
print('Forecast complete.')
print(f'forecast_df columns: {list(forecast_df.columns)}')
print(forecast_df.head(3))

# =============================================================================
# STEP 5: ASSEMBLE OUTPUT
# =============================================================================

output = pd.DataFrame({'datetime': pred_df['datetime'].values})

for feature in TARGET_FEATURES:
    tgt = forecast_df[forecast_df['target_name'] == feature].copy()
    assert not tgt.empty, f'No forecast output found for feature: {feature}'
    vals = tgt['0.5'].values[:PREDICTION_LENGTH]
    print(f'{feature}: min={vals.min():.2f}, max={vals.max():.2f}')  # debug
    output[feature] = vals

for col in FUTURE_COVARIATES + PASSTHROUGH_COLS:
    output[col] = pred_df[col].values

output = output[OUTPUT_COLS]

# =============================================================================
# STEP 6: SAVE OUTPUT
# =============================================================================

output_path = FILE_PATH.replace('_processed.csv', '_forecast.csv')
output.to_csv(output_path, index=False)

print(f'\nSaved -> {output_path}')
print(f'Output shape: {output.shape}')
print(output.head(3).to_string())