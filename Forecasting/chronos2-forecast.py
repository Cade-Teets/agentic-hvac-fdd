import pandas as pd
import numpy as np
import torch
import yaml
import os
import argparse
from pathlib import Path
from chronos import Chronos2Pipeline

# =============================================================================
# chronos2-forecast.py
# Config-driven Chronos-2 batch forecasting pipeline.
# Reads all forecast-ready _processed.csv files from input_dir/Qx/,
# runs Chronos-2 inference on each RTU-quarter combination,
# and writes _forecast.csv files to output_dir/Qx/.
#
# KNOWN LIMITATION: Future covariates (outside_air_temp, outside_humidity,
# outdoor_enthalpy) and passthrough columns (is_cooling, stage_1_active,
# stage_2_active) use observed values from the dataset rather than truly
# unknown future values. This pipeline cannot be applied to genuine future
# prediction without a separate source for these values.
# See Final Report Section 6.6.4.
# =============================================================================

TARGET_FEATURES = [
    'zone_temp',
    'supply_air_temp',
    'mixed_air_temp',
]

FUTURE_COVARIATES = [
    'outside_air_temp',
    'outside_humidity',
    'outdoor_enthalpy',
]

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


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_forecast_start(df, prediction_length):
    """
    Determines forecast start date as the midpoint of the available data,
    ensuring there are at least context_length rows before and
    prediction_length rows after the split point.
    """
    n = len(df)
    mid = n // 2
    return df['datetime'].iloc[mid]


def run_single_rtu(df, rtu_id, context_length, prediction_length, pipeline):
    """
    Runs Chronos-2 inference for a single RTU dataframe.
    Returns the output forecast DataFrame or None if data is insufficient.
    """
    df = df.sort_values('datetime').reset_index(drop=True)

    forecast_start = get_forecast_start(df, prediction_length)
    context_start = forecast_start - pd.Timedelta(hours=context_length)
    pred_end = forecast_start + pd.Timedelta(hours=prediction_length)

    context_df = df[(df['datetime'] >= context_start) & (df['datetime'] < forecast_start)].copy()
    pred_df = df[(df['datetime'] >= forecast_start) & (df['datetime'] < pred_end)].copy()

    if len(context_df) != context_length:
        print(f"  [{rtu_id}] Skipping: context window has {len(context_df)} rows, expected {context_length}.")
        return None
    if len(pred_df) != prediction_length:
        print(f"  [{rtu_id}] Skipping: prediction window has {len(pred_df)} rows, expected {prediction_length}.")
        return None

    ALL_COLS = TARGET_FEATURES + FUTURE_COVARIATES

    context_input = context_df[['datetime'] + ALL_COLS].rename(columns={'datetime': 'timestamp'}).copy()
    context_input['item_id'] = rtu_id

    future_input = pred_df[['datetime'] + FUTURE_COVARIATES].rename(columns={'datetime': 'timestamp'}).copy()
    future_input['item_id'] = rtu_id

    forecast_df = pipeline.predict_df(
        context_input,
        future_df=future_input,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column='item_id',
        timestamp_column='timestamp',
        target=TARGET_FEATURES,
    )

    output = pd.DataFrame({'datetime': pred_df['datetime'].values})
    for feature in TARGET_FEATURES:
        tgt = forecast_df[forecast_df['target_name'] == feature].copy()
        if tgt.empty:
            print(f"  [{rtu_id}] Warning: no forecast output for {feature}.")
            return None
        output[feature] = tgt['0.5'].values[:prediction_length]

    for col in FUTURE_COVARIATES + PASSTHROUGH_COLS:
        output[col] = pred_df[col].values

    output = output[OUTPUT_COLS]
    return output


def run_batch(config_path):
    config = load_config(config_path)
    fc_cfg = config['forecasting']

    input_dir = fc_cfg['input_dir']
    output_dir = fc_cfg['output_dir']
    quarters = fc_cfg['quarters']
    context_length = fc_cfg['context_length']
    prediction_length = fc_cfg['prediction_length']

    # Load Chronos-2 model once
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading Chronos-2 Base on {device}...")
    pipeline = Chronos2Pipeline.from_pretrained(
        'amazon/chronos-2',
        device_map=device,
    )
    print("Model loaded.\n")

    total_success = 0
    total_skipped = 0

    for quarter in quarters:
        src_folder = Path(input_dir) / quarter
        dst_folder = Path(output_dir) / quarter
        dst_folder.mkdir(parents=True, exist_ok=True)

        csv_files = sorted(src_folder.glob("BMS_RTU_*_processed.csv"))
        if not csv_files:
            print(f"[{quarter}] No files found in {src_folder}. Skipping.")
            continue

        print(f"[{quarter}] Processing {len(csv_files)} RTUs...")

        for csv_path in csv_files:
            # Extract RTU ID from filename: BMS_RTU_O01_processed.csv -> O01
            parts = csv_path.stem.split('_')
            rtu_id = parts[2]

            df = pd.read_csv(csv_path, parse_dates=['datetime'])
            df['datetime'] = pd.to_datetime(df['datetime'], utc=True).dt.tz_convert(None)

            print(f"  [{quarter}/{rtu_id}] Running forecast...")
            output = run_single_rtu(df, rtu_id, context_length, prediction_length, pipeline)

            if output is not None:
                out_filename = f"BMS_RTU_{rtu_id}_forecast.csv"
                out_path = dst_folder / out_filename
                output.to_csv(out_path, index=False)
                print(f"  [{quarter}/{rtu_id}] Saved -> {out_path}")
                total_success += 1
            else:
                total_skipped += 1

    print(f"\n=== Batch complete. Success: {total_success} | Skipped: {total_skipped} ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chronos-2 batch forecast pipeline")
    parser.add_argument("--config", type=str, default="configs/run_forecast.yaml",
                        help="Path to the forecast config yaml")
    args = parser.parse_args()
    run_batch(args.config)
