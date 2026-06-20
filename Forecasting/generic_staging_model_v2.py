import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path

# =============================================================================
# generic_staging_model_v2.py
# Advanced feature engineering pipeline for both BMS and forecast data.
#
# MODE PARAMETER (set in yaml under final_preprocessing_settings):
#   mode: "forecast"
#     - apply_quantile_transform fits QuantileTransformer on reference BMS data
#       (specified under transform_settings.reference_data_paths), then transforms
#       the forecasted window. Use this when input is a _forecast.csv.
#       Rationale: a 7-day forecast window is too narrow to produce a representative
#       distribution; the classifier was trained on full-season BMS scaling.
#       (See Final Report Section 6.6.4)
#
#   mode: "bms"
#     - apply_quantile_transform fits QuantileTransformer on the BMS data itself
#       (fit_transform per RTU), identical to the original BMS preprocessing logic.
#       Use this when input is full-season BMS processed data.
#       transform_settings.reference_data_paths is not required in this mode.
# =============================================================================


class AdvancedPipeline:
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self.raw_data_path = self.config['data_routing']['base_features_data_path']
        self.output_dir = self.config['data_routing']['advanced_features_output_dir']

    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    # -------------------------------------------------------------------------
    # DATA LOADERS
    # -------------------------------------------------------------------------

    def load_field_data(self, field_directory: str | Path) -> pd.DataFrame:
        df = pd.read_csv(field_directory)
        return df

    def load_sim_data(self, sim_directory: str | Path) -> pd.DataFrame:
        df = pd.read_csv(sim_directory)
        return df

    def load_forecasted_data(self, path: str) -> pd.DataFrame:
        """
        Loads forecasted RTU data and extracts rtu_id and quarter from filename.
        Expected filename format: BMS_RTU_<rtu_id>_<quarter>_forecast.csv
        """
        df = pd.read_csv(path)
        df['datetime'] = pd.to_datetime(df['datetime'])

        filename = Path(path).stem  # e.g., BMS_RTU_O25_Q1_forecast
        parts = filename.split('_')
        df['rtu_id'] = parts[2]    # e.g., O25
        df['quarter'] = parts[3]   # e.g., Q1

        return df

    def load_bms_data(self, bms_directory: str | Path) -> pd.DataFrame:
        """
        Crawls quarterly folders and ingests only the Office BMS data,
        identifying them by the 'O' prefix in the RTU ID.
        """
        bms_path = Path(bms_directory)
        office_dfs = []

        for file_path in bms_path.glob("Q*/BMS_RTU_*_processed.csv"):
            quarter = file_path.parent.name
            parts = file_path.stem.split('_')

            if len(parts) >= 3:
                rtu_id = parts[2]
            else:
                print(f"Skipping {file_path.name}: Unexpected naming structure.")
                continue

            if rtu_id.startswith('O'):
                df = pd.read_csv(file_path)
                df['quarter'] = quarter
                df['rtu_id'] = rtu_id
                office_dfs.append(df)

            print(f"Loaded {len(office_dfs)} Office files.")

        if office_dfs:
            office_df = pd.concat(office_dfs, ignore_index=True)
            if 'datetime' in office_df.columns:
                office_df['datetime'] = pd.to_datetime(office_df['datetime'])
            return office_df
        else:
            print("No Office data found in the specified directory.")
            return pd.DataFrame()

    def ingest_data(self):
        """Reads the raw CSV data into a DataFrame based on config flags."""
        try:
            settings = self.config.get('final_preprocessing_settings', {})
            if settings.get('load_bms'):
                print("Loading Office BMS data...")
                return self.load_bms_data(self.raw_data_path)
            if settings.get('load_field'):
                print("Loading Field data...")
                return self.load_field_data(self.raw_data_path)
            if settings.get('load_sim'):
                print("Loading Sim data...")
                return self.load_sim_data(self.raw_data_path)
            if settings.get('load_forecasted'):
                print("Loading forecasted data...")
                return self.load_forecasted_data(self.raw_data_path)
        except Exception as e:
            print(f"  -> Failed to ingest data: {e}")
            raise

    # -------------------------------------------------------------------------
    # FEATURE ENGINEERING
    # -------------------------------------------------------------------------

    def calculate_temperature_differentials(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['coil_temp_delta'] = df['mixed_air_temp'] - df['supply_air_temp']
        df['zone_supply_delta'] = df['zone_temp'] - df['supply_air_temp']
        df['outside_zone_delta'] = df['outside_air_temp'] - df['zone_temp']
        return df

    def drop_bad_rows(self, df: pd.DataFrame, target_condition: str = 'is_cooling') -> pd.DataFrame:
        df_clean = df.dropna()
        if target_condition in df_clean.columns:
            df_clean = df_clean[df_clean[target_condition]]
        else:
            print(f"Warning: Column '{target_condition}' not found. Skipping boolean filter.")
        return df_clean

    def filter_active_rtus(self, df, min_rows=100):
        rtu_counts = df['rtu_id'].value_counts()
        valid_rtus = rtu_counts[rtu_counts >= min_rows].index
        return df[df['rtu_id'].isin(valid_rtus)].copy()

    def add_label_column(self, df, label_name):
        df['label'] = label_name
        return df

    def execute_transformations(self, df):
        """Executes all feature engineering transformations."""
        df = self.calculate_temperature_differentials(df)
        df = self.drop_bad_rows(df, target_condition='is_cooling')
        settings = self.config.get('final_preprocessing_settings', {})
        if settings.get('drop_sparse_rows_bms'):
            df = self.filter_active_rtus(df)
        df = self.add_label_column(df, settings.get('label'))
        return df

    # -------------------------------------------------------------------------
    # QUANTILE TRANSFORM — MODE-AWARE
    # -------------------------------------------------------------------------

    def apply_quantile_transform(self, df):
        """
        Applies QuantileTransformer to delta features and produces _scaled columns.

        Mode is read from final_preprocessing_settings.mode in the config yaml:

          mode: "forecast"
            Fits transformer on full-season reference BMS data (reference_data_paths),
            then transforms the forecasted window. Required when input is a _forecast.csv,
            because a 7-day window produces a non-representative distribution that would
            misplace feature values relative to the classifier's training distribution.
            (See Final Report Section 6.6.4)

          mode: "bms"
            Fits and transforms on the input BMS data itself (fit_transform per RTU).
            Equivalent to the original BMS preprocessing logic. Use for full-season data.
        """
        from sklearn.preprocessing import QuantileTransformer

        feature_cols = self.config['transform_settings']['quantile_transform_features']
        scaled_features = [f"{col}_scaled" for col in feature_cols]
        settings = self.config.get('final_preprocessing_settings', {})
        mode = settings.get('mode', 'bms')  # Default to bms if not specified

        df_out = df.copy()

        if mode == 'forecast':
            # ------------------------------------------------------------------
            # FORECAST MODE: fit on full-season BMS reference data, transform forecast
            # ------------------------------------------------------------------
            reference_dir = self.config['transform_settings'].get('reference_data_dir')
            if not reference_dir:
                raise ValueError(
                    "mode='forecast' requires transform_settings.reference_data_dir "
                    "to be specified in the config yaml."
                )
            ref_paths = sorted(Path(reference_dir).glob("Q*/BMS_RTU_*_processed.csv"))
            if not ref_paths:
                raise FileNotFoundError(
                    f"No _processed.csv files found under {reference_dir}. "
                    "Check that forecast_ready folder exists and is populated."
                )

            ref_dfs = []
            for path in ref_paths:
                df_single = pd.read_csv(path)
                df_single['datetime'] = pd.to_datetime(
                    df_single['datetime'], utc=True
                ).dt.tz_localize(None)
                if 'rtu_id' not in df_single.columns:
                    df_single['rtu_id'] = Path(path).stem.split('_')[2]
                ref_dfs.append(df_single)

            df_ref = pd.concat(ref_dfs, ignore_index=True)
            # Compute delta features on reference data so they match feature_cols
            df_ref['coil_temp_delta'] = df_ref['mixed_air_temp'] - df_ref['supply_air_temp']
            df_ref['zone_supply_delta'] = df_ref['zone_temp'] - df_ref['supply_air_temp']
            df_ref['outside_zone_delta'] = df_ref['outside_air_temp'] - df_ref['zone_temp']
            df_ref = df_ref.dropna(subset=feature_cols)

            for rtu_id, ref_subset in df_ref.groupby('rtu_id'):
                forecast_subset = df_out[df_out['rtu_id'] == rtu_id]
                if forecast_subset.empty:
                    continue
                qt = QuantileTransformer(n_quantiles=min(1000, len(ref_subset)))
                qt.fit(ref_subset[feature_cols])
                df_out.loc[df_out['rtu_id'] == rtu_id, scaled_features] = qt.transform(
                    forecast_subset[feature_cols]
                )

            print("Quantile transform applied (forecast mode: fitted on BMS reference data).")

        elif mode == 'bms':
            # ------------------------------------------------------------------
            # BMS MODE: fit_transform on the data itself, per RTU
            # ------------------------------------------------------------------
            def fit_transform_rtu(df_subset):
                qt = QuantileTransformer(n_quantiles=min(1000, len(df_subset)))
                df_t = df_subset.copy()
                df_t[scaled_features] = qt.fit_transform(df_t[feature_cols])
                return df_t

            df_out = df_out.groupby('rtu_id', group_keys=False).apply(fit_transform_rtu)
            print("Quantile transform applied (bms mode: fitted on input data per RTU).")

        else:
            raise ValueError(
                f"Unknown mode '{mode}'. Set final_preprocessing_settings.mode "
                "to 'forecast' or 'bms' in the config yaml."
            )

        return df_out

    # -------------------------------------------------------------------------
    # EXPORT
    # -------------------------------------------------------------------------

    def export_processed_data(self, df):
        """Saves the dataframe to the target directory."""
        base_filename = self.config['data_routing']['output_name']
        os.makedirs(self.output_dir, exist_ok=True)
        final_filename = f"{base_filename}_processed.csv"
        full_path = os.path.join(self.output_dir, final_filename)
        df.to_csv(full_path, index=False)
        return full_path

    # -------------------------------------------------------------------------
    # ENTRY POINT
    # -------------------------------------------------------------------------

    def run(self):
        """Executes the end-to-end pipeline."""
        df = self.ingest_data()
        df_transformed = self.execute_transformations(df)
        df_transformed = self.apply_quantile_transform(df_transformed)
        output_path = self.export_processed_data(df_transformed)
        print(f"Processed data exported to: {output_path}")


if __name__ == "__main__":
    # Forecast mode example:
    #   test_config = "run_forecasted.yaml"  (must have mode: "forecast" in yaml)
    # BMS mode example:
    #   test_config = "configs/Cesar/run.yaml"  (must have mode: "bms" in yaml)
    test_config = "run_forecasted.yaml"
    pipeline = AdvancedPipeline(config_path=test_config)
    pipeline.run()
