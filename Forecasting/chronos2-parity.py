# =============================================================================
# chronos2-parity.py
# Predicted vs Actual — Parity Plots for Chronos-2 Forecast Evaluation
# =============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# =============================================================================
# CONFIG
# =============================================================================

ACTUAL_PATH   = 'BMS_RTU_O25_Q3_processed.csv'   # <-- 填入原始完整 CSV 路徑
FORECAST_PATH = 'BMS_RTU_O25_Q3_forecast.csv'   # <-- 填入 forecast CSV 路徑
OUTPUT_PATH   = 'parity_plots_O25_0817.png'

# =============================================================================
# LOAD DATA
# =============================================================================

def load_and_strip_tz(path):
    df = pd.read_csv(path, parse_dates=['datetime'])
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True).dt.tz_convert(None)
    return df.sort_values('datetime').reset_index(drop=True)


def slice_actual_to_forecast(actual_df: pd.DataFrame,
                              forecast_df: pd.DataFrame) -> pd.DataFrame:
    """
    從 actual_df 切出跟 forecast_df 時間範圍完全一樣的那幾列。
    自動從 forecast_df 的 datetime 欄推算起始和結束時間，
    不需要手動指定任何日期或 TARGET_FEATURES。
    """
    start = forecast_df['datetime'].min()
    end   = forecast_df['datetime'].max()

    sliced = actual_df[
        (actual_df['datetime'] >= start) &
        (actual_df['datetime'] <= end)
    ].copy().reset_index(drop=True)

    assert len(sliced) == len(forecast_df), (
        f'Row count mismatch: actual slice has {len(sliced)} rows, '
        f'forecast has {len(forecast_df)} rows. '
        f'Check for gaps in the original data.'
    )
    return sliced

EXCLUDE_COLS = {'datetime', 'is_cooling', 'stage_1_active', 'stage_2_active', 'outside_air_temp', 'outside_humidity', 'outdoor_enthalpy'}

def get_target_features(forecast_df: pd.DataFrame,
                        actual_df: pd.DataFrame) -> list:
    """
    自動從 forecast_df 推算 target features：
    取兩個 DataFrame 共有的數值欄位，排除 datetime。
    """
    shared_cols = set(forecast_df.columns) & set(actual_df.columns)
    shared_cols -= EXCLUDE_COLS

    numeric_cols = [
        col for col in forecast_df.columns
        if col in shared_cols
        and pd.api.types.is_numeric_dtype(forecast_df[col])
        and pd.api.types.is_numeric_dtype(actual_df[col])
    ]
    return numeric_cols


# =============================================================================
# PLOT
# =============================================================================

def plot_parity(actual_df: pd.DataFrame,
                forecast_df: pd.DataFrame,
                output_path: str) -> None:

    target_features = get_target_features(forecast_df, actual_df)
    n = len(target_features)
    ncols = 2
    nrows = (n + 1) // ncols

    fig = plt.figure(figsize=(7 * ncols, 6 * nrows))
    fig.suptitle(
        f'Chronos-2 Forecast — Predicted vs Actual\n'
        f'{forecast_df["datetime"].min().date()} to {forecast_df["datetime"].max().date()}',
        fontsize=14, fontweight='bold', y=1.01
    )

    gs = gridspec.GridSpec(nrows, ncols, hspace=0.42, wspace=0.32)

    for idx, feature in enumerate(target_features):
        ax = fig.add_subplot(gs[idx // ncols, idx % ncols])

        actual = actual_df[feature].values
        pred   = forecast_df[feature].values

        ax.scatter(actual, pred, alpha=0.6, s=18,
                   color='steelblue', edgecolors='none', label='Hourly point')

        lim_min = min(actual.min(), pred.min()) * 0.98
        lim_max = max(actual.max(), pred.max()) * 1.02
        ax.plot([lim_min, lim_max], [lim_min, lim_max],
                color='tomato', linewidth=1.4, linestyle='--',
                label='Perfect prediction')

        mae  = np.mean(np.abs(pred - actual))
        rmse = np.sqrt(np.mean((pred - actual) ** 2))

        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)
        ax.set_aspect('equal')
        ax.set_xlabel(f'Actual — {feature}', fontsize=9)
        ax.set_ylabel(f'Predicted — {feature}', fontsize=9)
        ax.set_title(feature.replace('_', ' ').title(), fontsize=10,
                     fontweight='bold', pad=6)

        metrics_text = f'MAE  = {mae:.3f}\nRMSE = {rmse:.3f}'
        ax.text(0.04, 0.96, metrics_text,
                transform=ax.transAxes,
                fontsize=8.5, verticalalignment='top',
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='lightgray', alpha=0.9))

        ax.legend(fontsize=8, loc='lower right')
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle=':', alpha=0.4)

    # 如果 feature 數量是奇數，隱藏最後一格空白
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

plot_parity(actual_df, forecast_df, OUTPUT_PATH)