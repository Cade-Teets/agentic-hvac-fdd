import pandas as pd
import numpy as np
import yaml
import os
from pathlib import Path

class AdvancedPipeline:
    def __init__(self, config_path):
    # config path pulls the yaml configuration
        self.config = self._load_config(config_path)
        # raw path pulls up dataset path
        self.raw_data_path = self.config['data_routing']['base_features_data_path']
        # output_dir pulls up output csv path
        self.output_dir = self.config['data_routing']['advanced_features_output_dir']

    # Loads the YAML translator (e.g., bms.yaml)
    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    

    def load_field_data(self, field_directory: str | Path) -> pd.DataFrame:
        """
        Loads Field RTU data from the specified
        """
        df = pd.read_csv(field_directory)
        return df
    
    def load_sim_data(self, sim_directory: str | Path) -> pd.DataFrame:
        """
        Loads Sim RTU data from the specified
        """
        df = pd.read_csv(sim_directory)
        return df

    # [NEW] Loads forecasted RTU data and extracts rtu_id and quarter from filename.
    # Expected filename format: BMS_RTU_O25_Q1_forecast.csv
    def load_forecasted_data(self, path: str) -> pd.DataFrame:
        """
        Loads forecasted RTU data and extracts rtu_id and quarter from filename.
        Expected filename format: BMS_RTU_<rtu_id>_<quarter>_forecast.csv
        """
        df = pd.read_csv(path)
        df['datetime'] = pd.to_datetime(df['datetime'])

        # Extract rtu_id and quarter from filename
        filename = Path(path).stem  # e.g., BMS_RTU_O25_Q1_forecast
        parts = filename.split('_')
        df['rtu_id'] = parts[2]    # e.g., O25
        df['quarter'] = parts[3]   # e.g., Q1

        return df

    def load_bms_data(self, bms_directory: str | Path) -> pd.DataFrame:
        """
        Crawls quarterly folders and ingests only the Office BMS data,
        identifying them by the 'O' prefix in the RTU ID 
        (e.g., BMS_RTU_O40_processed.csv).
        """
        bms_path = Path(bms_directory)
        office_dfs = []

        settings = self.config.get('final_preprocessing_settings', {})

        # Updated glob to be slightly more targeted based on your filename
        for file_path in bms_path.glob("Q*/BMS_RTU_*_processed.csv"):
        
            # Extract the quarter from the parent folder (e.g., 'Q1')
            quarter = file_path.parent.name
        
            # Split the stem: 'BMS_RTU_O40_processed' -> ['BMS', 'RTU', 'O40', 'processed']
            parts = file_path.stem.split('_')
        
            if len(parts) >= 3:
                rtu_id = parts[2]  # This safely grabs 'O40', 'O01', etc.
            else:
                print(f"Skipping {file_path.name}: Unexpected naming structure.")
                continue 

            # Filter: Explicitly look for the 'O' prefix
            if rtu_id.startswith('O'):
                df = pd.read_csv(file_path)
            
                # Tag the data so you know where it came from after concatenation
                df['quarter'] = quarter
                df['rtu_id'] = rtu_id
            
                office_dfs.append(df)

            print(f"Loaded {len(office_dfs)} Office files.")

        # Combine and finalize
        if office_dfs:
            office_df = pd.concat(office_dfs, ignore_index=True)
        
            if 'datetime' in office_df.columns:
                office_df['datetime'] = pd.to_datetime(office_df['datetime'])
            
            return office_df
        else:
            print("No Office data found in the specified directory.")
            return pd.DataFrame()

        
    def ingest_data(self):
        """Reads the raw CSV data into a DataFrame."""
        try:
            settings = self.config.get('final_preprocessing_settings', {})
            if settings.get('load_bms'):
                print("Loading Office BMS data...")
                df = self.load_bms_data(self.raw_data_path)
                return df
            if settings.get('load_field'):
                print("Loading Field data...")
                df = self.load_field_data(self.raw_data_path)
                return df
            if settings.get('load_sim'):
                print("Loading Sim data...")
                df = self.load_sim_data(self.raw_data_path)
                return df
            # [NEW] Load forecasted data if load_forecasted is set to true in config
            if settings.get('load_forecasted'):
                print("Loading forecasted data...")
                df = self.load_forecasted_data(self.raw_data_path)
                return df
        except Exception as e:
            print(f"  -> Failed to ingest data: {e}")
            raise

    
    def calculate_temperature_differentials(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates temperature differentials across the coils and the zone.
        """
        df = df.copy()

        # How much the air is conditioned across the coils
        df['coil_temp_delta'] = df['mixed_air_temp'] - df['supply_air_temp']

        # How effectively the conditioned air changes the room temperature
        df['zone_supply_delta'] = df['zone_temp'] - df['supply_air_temp']

        # Impact of outside air compared to the current zone temperature (return proxy)
        df['outside_zone_delta'] = df['outside_air_temp'] - df['zone_temp']

        return df


    def drop_bad_rows(self, df: pd.DataFrame, target_condition: str = 'is_cooling') -> pd.DataFrame:
        """
        Cleans the DataFrame by dropping missing values and filtering 
        for a specific operational state (e.g., when the system is actively cooling).
        """
        # 1. Drop rows with any missing values (NaNs)
        df_clean = df.dropna()
    
        # 2. Keep only rows where the target_condition is True
        if target_condition in df_clean.columns:
            # Since it's a boolean column, we can use it directly as a mask
            df_clean = df_clean[df_clean[target_condition]]
        else:
            print(f"Warning: Column '{target_condition}' not found. Skipping boolean filter.")
        
        return df_clean


    def filter_active_rtus(self, df, min_rows=100):
        # 1. Count the rows for each RTU
        rtu_counts = df['rtu_id'].value_counts()
    
        # 2. Get a list of RTUs that meet the threshold
        valid_rtus = rtu_counts[rtu_counts >= min_rows].index
    
        # 3. Filter and return the clean dataframe
        return df[df['rtu_id'].isin(valid_rtus)].copy()

    
    def add_label_column(self, df, label_name):
        # Creates a new column called 'label' and fills every row with the label_name
        df['label'] = label_name
        return df


    def execute_transformations(self, df):
        """Executes all feature engineering transformations."""

        # 1. Calculate temperature differentials
        df = self.calculate_temperature_differentials(df)
        # 2. Drop bad rows based on missing values and operational state
        df = self.drop_bad_rows(df, target_condition='is_cooling')
        # 3. Optionally filter out RTUs that don't have enough data points
        settings = self.config.get('final_preprocessing_settings', {})     
        if settings.get('drop_sparse_rows_bms'):
            df = self.filter_active_rtus(df)
        # 4. Add a label column based on the YAML config (e.g., 'Unfaulted', 'Staging', 'Unlabeled')
        df = self.add_label_column(df, settings.get('label'))
        
        return df
    
    
    def export_processed_data(self, df):
        """
        Saves the dataframe to the target directory. 
        Creates the folder if it doesn't exist.
        """

        base_filename = self.config['data_routing']['output_name']

        # 1. Create the target folder if it is missing
        os.makedirs(self.output_dir, exist_ok=True)
    
        # 2. Build the final dynamic file path
        final_filename = f"{base_filename}_processed.csv"
        full_path = os.path.join(self.output_dir, final_filename)
    
        # 3. Save the file (index=False prevents Pandas from saving the row numbers)
        df.to_csv(full_path, index=False)
    
        return full_path

    # [UPDATED] Fits QuantileTransformer per RTU on reference BMS data, then transforms forecasted data.
    # This ensures scaled values are consistent with the distribution the classifier was trained on.
    def apply_quantile_transform(self, df):
        """
        Fits QuantileTransformer per RTU on reference BMS processed data,
        then transforms the forecasted data using the fitted transformer.
        Does not drop original columns.
        """
        from sklearn.preprocessing import QuantileTransformer

        feature_cols = self.config['transform_settings']['quantile_transform_features']
        scaled_features = [f"{col}_scaled" for col in feature_cols]
        reference_paths = self.config['transform_settings']['reference_data_paths']

        # Load and concatenate all reference BMS data, then compute delta features for fitting
        ref_dfs = []
        for path in reference_paths:
            df_single = pd.read_csv(path)
            df_single['datetime'] = pd.to_datetime(df_single['datetime'], utc=True).dt.tz_localize(None)
            # Extract rtu_id from filename if not present (e.g., BMS_RTU_O25_Q3_processed.csv)
            if 'rtu_id' not in df_single.columns:
                df_single['rtu_id'] = Path(path).stem.split('_')[2]
            ref_dfs.append(df_single)
        df_ref = pd.concat(ref_dfs, ignore_index=True)
        df_ref['coil_temp_delta'] = df_ref['mixed_air_temp'] - df_ref['supply_air_temp']
        df_ref['zone_supply_delta'] = df_ref['zone_temp'] - df_ref['supply_air_temp']
        df_ref['outside_zone_delta'] = df_ref['outside_air_temp'] - df_ref['zone_temp']
        df_ref = df_ref.dropna(subset=feature_cols)

        # Fit one transformer per RTU on the reference data, then transform the forecasted data
        df_out = df.copy()
        for rtu_id, ref_subset in df_ref.groupby('rtu_id'):
            forecast_subset = df_out[df_out['rtu_id'] == rtu_id]
            if forecast_subset.empty:
                continue
            qt = QuantileTransformer(n_quantiles=min(1000, len(ref_subset)))
            qt.fit(ref_subset[feature_cols])
            df_out.loc[df_out['rtu_id'] == rtu_id, scaled_features] = qt.transform(
                forecast_subset[feature_cols]
            )

        print("Quantile transformation applied successfully (fitted on reference BMS data).")
        return df_out

    # Runs all the functions above 
    def run(self):
        """Executes the end-to-end preprocessing pipeline."""

        # 1. Ingest the raw data
        df = self.ingest_data()
        # 2. Execute all transformations
        df_transformed = self.execute_transformations(df)
        # 3. [NEW] Apply quantile transform to generate _scaled columns for fault detection
        df_transformed = self.apply_quantile_transform(df_transformed)
        # 4. Export the processed data to the target directory
        output_path = self.export_processed_data(df_transformed)   
        print(f"Processed data exported to: {output_path}")



if __name__ == "__main__":
    # Example usage:
    test_config = "run_forecasted.yaml"
    pipeline = AdvancedPipeline(config_path=test_config)
    pipeline.run()
