# =============================================================================
# chronos2-timeseries.py
# Predicted vs Actual — Time Series Line Plots for Chronos-2 Forecast Evaluation
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================

ACTUAL_PATH   = 'BMS_RTU_O25_Q3_processed.csv'   # <-- fill in your original full CSV path
FORECAST_PATH = 'BMS_RTU_O25_Q3_forecast.csv'   # <-- fill in your forecast CSV path
OUTPUT_PATH   = 'timeseries_plots_O25_0817.png'

# Directly fill in the actual values for future covariates and passthrough columns as placeholders.
EXCLUDE_COLS = {
    'datetime',
    'is_cooling',
    'stage_1_active',
    'stage_2_active',
    'outside_air_temp',
    'outside_humidity',
    'outdoor_enthalpy',
}

# =============================================================================
# FUNCTIONS
# =============================================================================

def load_and_strip_tz(path):
    df = pd.read_csv(path, parse_dates=['datetime'])
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True).dt.tz_convert(None)
    return df.sort_values('datetime').reset_index(drop=True)


def slice_actual_to_forecast(actual_df: pd.DataFrame,
                              forecast_df: pd.DataFrame) -> pd.DataFrame:
    start = forecast_df['datetime'].min()
    end   = forecast_df['datetime'].max()
    sliced = actual_df[
        (actual_df['datetime'] >= start) &
        (actual_df['datetime'] <= end)
    ].copy().reset_index(drop=True)
    assert len(sliced) == len(forecast_df), (
        f'Row count mismatch: actual={len(sliced)}, forecast={len(forecast_df)}'
    )
    return sliced


def get_target_features(forecast_df: pd.DataFrame,
                        actual_df: pd.DataFrame) -> list:
    shared_cols = set(forecast_df.columns) & set(actual_df.columns)
    shared_cols -= EXCLUDE_COLS
    return [
        col for col in forecast_df.columns
        if col in shared_cols
        and pd.api.types.is_numeric_dtype(forecast_df[col])
        and pd.api.types.is_numeric_dtype(actual_df[col])
    ]


def plot_timeseries(actual_df: pd.DataFrame,
                    forecast_df: pd.DataFrame,
                    output_path: str) -> None:

    target_features = get_target_features(forecast_df, actual_df)
    n     = len(target_features)
    ncols = 2
    nrows = (n + 1) // ncols

    fig = plt.figure(figsize=(14, 5 * nrows))
    fig.suptitle(
        f'Chronos-2 Forecast — Predicted vs Actual\n'
        f'{forecast_df["datetime"].min().date()} to {forecast_df["datetime"].max().date()}',
        fontsize=14, fontweight='bold', y=1.01
    )

    gs = gridspec.GridSpec(nrows, ncols, hspace=0.45, wspace=0.28)

    for idx, feature in enumerate(target_features):
        ax = fig.add_subplot(gs[idx // ncols, idx % ncols])

        x       = actual_df['datetime'].values
        actual  = actual_df[feature].values
        pred    = forecast_df[feature].values

        # Q10 / Q90 shading (if available)
        q10_col = f'{feature}_q10'
        q90_col = f'{feature}_q90'
        if q10_col in forecast_df.columns and q90_col in forecast_df.columns:
            q10 = forecast_df[q10_col].values
            q90 = forecast_df[q90_col].values
            ax.fill_between(x, q10, q90,
                            alpha=0.25, color='tomato', label='Q10–Q90 interval')

        # Actual values: solid blue line
        ax.plot(x, actual, color='steelblue', lw=1.5, label='Actual')

        # Predicted values: dashed tomato line (Q50)
        ax.plot(x, pred, color='tomato', lw=1.5, linestyle='--', label='Predicted (Q50)')

        # Metrics
        mae  = np.mean(np.abs(pred - actual))
        rmse = np.sqrt(np.mean((pred - actual) ** 2))

        metrics_text = f'MAE  = {mae:.3f}\nRMSE = {rmse:.3f}'
        ax.text(0.02, 0.97, metrics_text,
                transform=ax.transAxes,
                fontsize=8.5, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='lightgray', alpha=0.9))

        ax.set_title(feature.replace('_', ' ').title(),
                     fontsize=10, fontweight='bold', pad=6)
        ax.set_xlabel('Datetime', fontsize=9)
        ax.set_ylabel(feature, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.tick_params(axis='x', rotation=30)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.4)

    if n % ncols != 0:
        fig.add_subplot(gs[nrows - 1, ncols - 1]).set_visible(False)

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'\nSaved -> {output_path}')


# =============================================================================
# MAIN
# =============================================================================

forecast_df = load_and_strip_tz(FORECAST_PATH)
actual_full = load_and_strip_tz(ACTUAL_PATH)

actual_df = slice_actual_to_forecast(actual_full, forecast_df)

print(f'Forecast window : {forecast_df["datetime"].min()} -> {forecast_df["datetime"].max()}')
print(f'Actual slice    : {len(actual_df)} rows')
print(f'Target features : {get_target_features(forecast_df, actual_df)}')

plot_timeseries(actual_df, forecast_df, OUTPUT_PATH)