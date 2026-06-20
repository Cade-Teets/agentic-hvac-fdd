import os
import pandas as pd
import numpy as np
import yaml
import re
import glob
import psychrolib
from pydantic import ValidationError
from src.schemas.data_schema import SCHEMA_REGISTRY

# Ensure SI units are set globally for psychrolib (Celsius)
psychrolib.SetUnitSystem(psychrolib.SI)


class BasePipeline:
    # Initialize the attributes.
    def __init__(self, config_path):

        # config path pulls the yaml configuration
        self.config = self._load_config(config_path)

        # raw path pulls up dataset path
        self.raw_data_path = self.config['data_routing']['raw_data_path']
        # output_dir pulls up output csv path
        self.output_dir = self.config['data_routing']['base_features_output_dir']
        
        # Just a label, not useful at the moment.
        self.baseline_preprocesseed = None


    # Loads the YAML translator (e.g., bms.yaml)
    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)


    def _split_bms_to_rtus(self, df: pd.DataFrame) -> dict:
        """Splits a wide dataset into a dictionary of RTU-specific DataFrames in-memory."""
        timestamp_col = 'Timestamp'
    
        # Updated regex to handle letters like 'O' or 'WH' before the unit numbers
        rtu_pattern = re.compile(r'(RTU\s[A-Za-z]*\d+)')
    
        rtus = set()
        shared_cols = []
        rtu_col_map = {}

        # 1. Categorize columns
        for col in df.columns:
            if col == timestamp_col:
                continue
        
            match = rtu_pattern.search(col)
            if match:
                # group(1) will now dynamically capture "RTU 001", "RTU O01", or "RTU WH60"
                rtu_id = match.group(1)
                rtus.add(rtu_id)
                if rtu_id not in rtu_col_map:
                    rtu_col_map[rtu_id] = []
                rtu_col_map[rtu_id].append(col)
            else:
                shared_cols.append(col)

        rtu_dfs = {}
    
        # 2. Build the dataset for each unit
        for rtu in sorted(rtus):
            keep_cols = [timestamp_col] + shared_cols + rtu_col_map[rtu]
            df_rtu = df[keep_cols].copy()
        
            # 3. Strip prefixes for RTU-specific columns
            rename_map = {}
            for col in rtu_col_map[rtu]:
                # This cleanly removes "RTU WH60" leaving just "Discharge Temperature"
                base_name = col.split(f"{rtu}")[-1].strip()
                rename_map[col] = base_name
            
            df_rtu.rename(columns=rename_map, inplace=True)
            rtu_dfs[rtu] = df_rtu

        return rtu_dfs


    # Renames columns according ot yaml configuration
    def ingest_and_translate(self) -> dict:
        """Loads raw data, applies structural splits if configured, and translates columns."""
    
        # 1. Load Raw Data
        df = pd.read_csv(self.raw_data_path)
    
        # 2. Check configuration for preprocessing rules
        preprocessing_rules = self.config.get('pipeline_settings', {})

        # Route through the splitter if flagged
        if preprocessing_rules.get('requires_dataset_splitting', False):
            rtu_datasets = self._split_bms_to_rtus(df)
        else:
            # Wrap standard datasets in a dictionary for consistent downstream iteration
            rtu_datasets = {'default_unit': df}
        
        # 3. Apply standard YAML column mapping to all DataFrames in the dictionary
        column_mapping = self.config.get('column_mapping', {})
    
        translated_datasets = {}
        for unit_id, unit_df in rtu_datasets.items():
            # Only rename columns that exist in the mapping to avoid errors
            rename_dict = {k: v for k, v in column_mapping.items() if k in unit_df.columns}
            unit_df.rename(columns=rename_dict, inplace=True)
            translated_datasets[unit_id] = unit_df
        
        return translated_datasets


    # Cleans datastamps, converts to datetime objects with 1 hour intervals
    def _clean_timestamps(self, df: pd.DataFrame, time_col: str = 'datetime', agg_method: str = 'floor') -> pd.DataFrame:
        """
        Cleans datastamps using robust regex, converts to datetime objects, 
        and applies configurable hourly aggregation.
        """
        # 1. Prevent crashes if the target column doesn't exist
        if time_col not in df.columns:
            return df

        # Converts to string
        df[time_col] = df[time_col].astype(str)
    
        # Replace any letter with space (Removes 'T', 'AM/PM', 'Chicago')
        df[time_col] = df[time_col].str.replace(r'[a-zA-Z]', ' ', regex=True)
    
        # Clean up extra spaces (e.g., if "PM" left behind two spaces)
        df[time_col] = df[time_col].str.replace(r'\s+', ' ', regex=True).str.strip()
    
        # Convert to Datetime
        df[time_col] = pd.to_datetime(df[time_col], utc=True, format='mixed')
        # --------------------------------

        # --- DYNAMIC AGGREGATION ---
        if agg_method == 'floor':
            # Floor to the nearest hour
            df[time_col] = df[time_col].dt.floor('H')
        elif agg_method == 'round':
            # Round to the nearest hour (for weather API drift)
            df[time_col] = df[time_col].dt.round('H')
        elif agg_method is None:
            # Keep exact minutes/seconds (Crucial for COV forward-filling)
            pass 

        return df


    # Cleans strings in temp and % columns for bms datasets
    def _strip_strings_and_cast(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in df.columns:
            if col == 'datetime':
                continue
            # Check the first valid row to see if it contains a string symbol
            sample = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else ""
            
            if "°F" in sample or "%" in sample:
                df[col] = df[col].astype(str).str.replace(r'[°F%]', '', regex=True).str.strip()
                df[col] = df[col].astype(float)

        return df


    # Converts farenheit to celsius for some datasets
    def _convert_f_to_c(self, df: pd.DataFrame) -> pd.DataFrame:
        # Pure math function: converts Fahrenheit to Celsius.
        temp_cols = [col for col in df.columns if 'temp' in col]
        df[temp_cols] = (df[temp_cols] - 32) * 5 / 9
        df[temp_cols] = df[temp_cols].round(1)

        return df


    def _drop_encoded_command_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes base64-encoded cooling stage command columns before processing."""
        command_cols = [col for col in df.columns if 'Command' in col]
        df.drop(columns=command_cols, inplace=True, errors='ignore')
        return df
    

    def _aggregate_hourly(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Dynamically aggregates high-frequency data into 1-hour windows.
        Applies 'max' for staging status and 'mean' for all other columns.
        """
        agg_logic = {}
        for col in df.columns:
            if col == 'datetime':
                continue
            # Use MAX for staging to capture if it was ever active in that hour
            if col == 'staging_status':
                agg_logic[col] = 'max'
            # Use MEAN for temperatures and demand
            else:
                agg_logic[col] = 'mean'

        return df.groupby('datetime').agg(agg_logic).reset_index()


    def replace_zeros_with_nan(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Scans the DataFrame and converts any 0.0 values to NaN.
        """
        # Replaces exactly 0.0 with numpy's NaN
        return df.replace(0.0, np.nan)
    

    # Execute light transformations that don't add columns to datasets
    def execute_light_transformations(self, df: pd.DataFrame) -> pd.DataFrame:
        # 1. Always clean timestamps
        df = self._clean_timestamps(df)

        # 2.Always sort values chronologically
        df = df.sort_values('datetime').reset_index(drop=True)

        # 3. Filter out unwanted encoded columns immediately
        df = self._drop_encoded_command_columns(df)

        # 4. Check config flags for conditional transformations
        settings = self.config.get('pipeline_settings', {})
        if settings.get('requires_strip_and_cast'):
            df = self._strip_strings_and_cast(df)

        if settings.get('requires_zero_to_nan'):
            df = self.replace_zeros_with_nan(df)

        if settings.get('requires_F_to_C'):
            df = self._convert_f_to_c(df)
        
        # 5. DYNAMIC AGGREGATION
        df = self._aggregate_hourly(df)

        return df


    # Converges the staging meaning for simulation to allign with bms
    def _converge_staging_meaning_sim(self, df: pd.DataFrame) -> pd.DataFrame:
        # Converts the 'staging_status' float into Boolean binary flags.
        
        # Stage 1 is active if the value is 0.67 or 1.0
        df['stage_1_active'] = df['staging_status'] >= 0.66
        
        # Stage 2 is only active if the value is 1.0
        df['stage_2_active'] = df['staging_status'] > 0.99
        
        return df


    # Add mixed air to BMS using MAT-2024 folder
    def _add_mixed_air(self, df: pd.DataFrame, unit_id: str) -> pd.DataFrame:
        """Ingests wide-format MAT data, finds the target column, and merges it."""
    
        settings = self.config.get('pipeline_settings', {})
        mat_dir = settings.get('external_mixed_temp_data_path')
    
        if not mat_dir or not os.path.exists(mat_dir):
            return df

        # 1. Ingest and stitch the monthly CSVs
        all_files = glob.glob(os.path.join(mat_dir, "*.csv"))
        if not all_files:
            return df
        
        mat_df = pd.concat([pd.read_csv(f) for f in all_files], ignore_index=True)
    
        # 2. Search the column headers for this specific RTU
        target_col = None
        for col in mat_df.columns:
            # Looks for columns containing BOTH the unit (e.g. "RTU O41") AND the sensor type
            if unit_id in col and 'Mixed Temperature' in col:
                target_col = col
                break
            
        # 3. The "Bail Out" (If RTU O41 doesn't have a column, skip the merge)
        if not target_col:
            return df
        
        # 4. Filter for JUST the universal Timestamp and this RTU's specific column
        mat_subset = mat_df[['Timestamp', target_col]].copy()
    
        # Clean the external timestamps to match the BMS hourly floor
        mat_subset = self._clean_timestamps(mat_subset, time_col='Timestamp')
    
        # Rename to the Pydantic standard
        mat_subset.rename(columns={target_col: 'mixed_air_temp'}, inplace=True)
    
        # Because _convert_f_to_c looks for 'temp' in the column name, 
        # it will automatically find and convert 'mixed_air_temp'!
        mat_subset = self._strip_strings_and_cast(mat_subset)
        mat_subset = self._convert_f_to_c(mat_subset)

        # average the high-frequency data
        mat_subset = mat_subset.groupby('Timestamp').mean().reset_index()

        # 5. Perform the As-Of Merge
        df = df.sort_values('datetime')
        mat_subset = mat_subset.sort_values('Timestamp')
    
        merged_df = pd.merge_asof(
            df,
            mat_subset,
            left_on='datetime',
            right_on='Timestamp',
            direction='nearest',
            tolerance=pd.Timedelta('1 hour')
        )
    
        if 'Timestamp' in merged_df.columns:
            merged_df.drop(columns=['Timestamp'], inplace=True)
        
        return merged_df


    def _add_cooling_stage(self, df: pd.DataFrame, unit_id: str) -> pd.DataFrame:
        """
        Ingests wide-format COV cooling stage data, preserves boolean flags, 
        and backward-merges it into the hourly baseline.
        """
        settings = self.config.get('pipeline_settings', {})
        cs_dir = settings.get('external_cooling_stage_data_path')
    
        if not cs_dir or not os.path.exists(cs_dir):
            print(f"⚠️ Warning: Cooling Stage directory not found. Skipping merge.")
            return df

        # 1. Ingest and stitch the monthly CSVs
        all_files = glob.glob(os.path.join(cs_dir, "*.csv"))
        if not all_files:
            return df
        
        cs_df = pd.concat([pd.read_csv(f, low_memory=False) for f in all_files], ignore_index=True)
    
        # 2. Search the column headers for this specific RTU's stages
        stage1_col, stage2_col = None, None
        for col in cs_df.columns:
            if unit_id in col and 'Cooling Stage 01' in col:
                stage1_col = col
            elif unit_id in col and 'Cooling Stage 02' in col:
                stage2_col = col
            
        # 3. The "Bail Out" (If this RTU isn't in the dataset, skip it)
        if not stage1_col and not stage2_col:
            return df
        
        # 4. Filter for the universal Timestamp and the discovered stages
        cols_to_keep = ['Timestamp']
        if stage1_col: cols_to_keep.append(stage1_col)
        if stage2_col: cols_to_keep.append(stage2_col)
    
        cs_subset = cs_df[cols_to_keep].copy()
    
        # --- COV SPECIFIC PREPROCESSING ---
    
        # A. Clean the Timestamp but KEEP EXACT MINUTES/SECONDS
        # agg_method=None bypasses the flooring logic so we don't distort the COV events
        cs_subset = self._clean_timestamps(cs_subset, time_col='Timestamp', agg_method=None)
    
        # B. Sort chronologically (Crucial before forward-filling)
        cs_subset = cs_subset.sort_values('Timestamp')
    
        # C. Drop Duplicates
        cs_subset = cs_subset.drop_duplicates(subset=['Timestamp'], keep='last')

        # D. Forward-fill the gaps to drag the 'True'/'False' state forward, then fill initial NaNs
        cs_subset = cs_subset.ffill()
        cs_subset = cs_subset.fillna(False)
    
        # E. Map the raw column names to your Pydantic schema's boolean fields
        rename_dict = {}
        if stage1_col: rename_dict[stage1_col] = 'stage_1_active'
        if stage2_col: rename_dict[stage2_col] = 'stage_2_active'
    
        cs_subset.rename(columns=rename_dict, inplace=True)
    
        # Force the columns to be explicitly boolean type 
        for col in rename_dict.values():
            if col in cs_subset.columns:
                cs_subset[col] = cs_subset[col].astype(bool)
            
        # 5. Perform the As-Of Merge
        df = df.sort_values('datetime')
    
        merged_df = pd.merge_asof(
            df,
            cs_subset,
            left_on='datetime',
            right_on='Timestamp',
            direction='backward' 
            # NOTE: No tolerance limit allows the merge to look back indefinitely to find the last COV state
        )
    
        # Clean up the redundant timestamp
        if 'Timestamp' in merged_df.columns:
            merged_df.drop(columns=['Timestamp'], inplace=True)
        
        return merged_df


    # Weather data for BMS
    def _add_weather(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ingests weather data based on the YAML config, preprocesses it to match 
        the hourly BMS baseline, and merges specific features (e.g., humidity).
        """
        # 1. Fetch the weather data path from the pipeline settings
        settings = self.config.get('pipeline_settings', {})
        weather_path = settings.get('external_weather_data_path') 
    
        if not weather_path:
            print("⚠️ Warning: 'weather_data_path' not found in YAML. Skipping weather merge.")
            return df

        # 2. Ingest the external weather dataset
        try:
            weather_df = pd.read_csv(weather_path)
        except Exception as e:
            print(f"❌ Error loading weather data from {weather_path}: {e}")
            return df
        
        # 3. Preprocess Weather Timestamps
        weather_time_col = 'valid' 

        weather_df = self._clean_timestamps(weather_df, time_col=weather_time_col, agg_method='round')

        # 4. Subset to only the necessary columns
        weather_subset = weather_df[[weather_time_col, 'relh']].copy()
    
        # Rename to match your Pydantic Schema (BuildingDataSchemaV2)
        weather_subset.rename(columns={'relh': 'outside_humidity'}, inplace=True)
    
        # 5. Merge the datasets
        # Since BOTH datasets are now cleanly hourly, merge_asof with a strict tolerance is perfect.
        df = df.sort_values('datetime')
        weather_subset = weather_subset.sort_values(weather_time_col)
    
        merged_df = pd.merge_asof(
            df,
            weather_subset,
            left_on='datetime',
            right_on=weather_time_col,
            direction='nearest', # Grabs the closest hourly reading
            tolerance=pd.Timedelta('1 hour') # Prevents merging data if weather API was down for a day
        )
    
        # Clean up the redundant weather timestamp column if the names differed
        if weather_time_col != 'datetime' and weather_time_col in merged_df.columns:
            merged_df.drop(columns=[weather_time_col], inplace=True)
    
        return merged_df
    

    def add_enthalpy(self, df: pd.DataFrame, temp_col: str, rh_col: str, pressure_pa: float = 101325.0) -> pd.DataFrame:
        """
        Calculates and adds enthalpy to the dataframe using psychrolib.
        Assumes temperature is in Celsius and Relative Humidity is a percentage (0-100).
        """
        def calc_enthalpy(row):
            tdb = row[temp_col]
            # Psychrolib expects RH as a decimal ratio (0.0 to 1.0)
            rh = row[rh_col] if row[rh_col] <= 1.0 else row[rh_col] / 100.0
            
            try:
                # 1. Calculate Humidity Ratio (W) from RH and Temperature
                w = psychrolib.GetHumRatioFromRelHum(tdb, rh, pressure_pa)
                # 2. Calculate Moist Air Enthalpy (J/kg)
                h = psychrolib.GetMoistAirEnthalpy(tdb, w)
                return h
            except Exception:
                return np.nan

        # Apply calculation row-wise (psychrolib is not fully vectorized)
        df['outdoor_enthalpy'] = df.apply(calc_enthalpy, axis=1)
        return df
            

    def add_cooling_status(self, df: pd.DataFrame, dataset_type: str, power_threshold: float = 3000.0) -> pd.DataFrame:
        """
        Adds a boolean 'is_cooling' column to indicate if the RTU is actively cooling,
        preserving the original dataset length.
        """
        dataset_type = dataset_type.lower()
        
        if dataset_type in ['lbnl sim', 'bms']:
            if 'stage_1_active' in df.columns and 'stage_2_active' in df.columns:
                # Evaluates to True if either stage 1 or stage 2 is running
                df['is_cooling'] = (df['stage_1_active'] > 0) | (df['stage_2_active'] > 0)
            else:
                raise KeyError(f"Expected 'stage_1_active' and 'stage_2_active' in {dataset_type} dataset.")
                
        elif dataset_type == 'lbnl field':
            if 'RTU_TOT_WATT' in df.columns:
                # Evaluates to True if compressor power exceeds the idle draw threshold
                df['is_cooling'] = df['RTU_TOT_WATT'] > power_threshold
            else:
                raise KeyError("Expected 'RTU_TOT_WATT' column in the field dataset.")
                
        else:
            raise ValueError("building_metadata.name must be 'LBNL Sim', 'BMS', or 'LBNL Field'.")
            
        return df


    # Executes light transformations that results in additional columns to datasets
    def additional_baseline_columns(self, df: pd.DataFrame, unit_id: str) -> pd.DataFrame:
        # Check config flags for conditional transformations
        settings = self.config.get('pipeline_settings', {})
        name = self.config.get('building_metadata', {}).get('name')

        if settings.get('requires_stg_conversion'):
            df = self._converge_staging_meaning_sim(df)
        if settings.get('requires_weather_data'):
            df = self._add_weather(df)
        if settings.get('requires_mixed_temp_data'):
            df = self._add_mixed_air(df, unit_id)
        if settings.get('requires_cooling_stage_data'):
            df = self._add_cooling_stage(df, unit_id)
        
        df = self.add_enthalpy(df, 'outside_air_temp', 'outside_humidity')
        df = self.add_cooling_status(df, name)

        return df


    # This utilizes pydantic to verify that the dataset adheres to the baseline schema,
    # outlined in the yaml configuration.
    def validate(self, df: pd.DataFrame):
        """Passive Audit: Reports outliers but ignores NaNs and preserves the original DF."""
        # defaults to v1 if no version key exists
        version_key = self.config.get('pipeline_settings', {}).get('schema_version', 'v1')
        SchemaClass = SCHEMA_REGISTRY.get(version_key)

        # 1. Create a temporary 'Audit List'
        # We replace NaN with None ONLY for Pydantic's eyes.
        audit_records = df.replace({np.nan: None}).to_dict(orient='records')
        
        outliers = []

        # 2. Check for physical boundary violations
        for i, row in enumerate(audit_records):
            try:
                SchemaClass(**row)
            except ValidationError as e:
                for error in e.errors():
                    # We only care about 'value' errors (outliers), not 'missing' errors
                    if error['type'] != 'missing':
                        col = error['loc'][0]
                        outliers.append(f"Row {i} | {col}: {row.get(col)} -> {error['msg']}")

        # 3. Report Outliers (Hard error only for impossible physics)
        if outliers:
            print(f"\nALERT: Found {len(outliers)} physical outliers!")
            for issue in outliers[:5]:
                print(f"  - {issue}")
            # You can decide to raise an error here or just log it
            # raise ValueError("Impossible physics detected.")

        # 4. Return the ORIGINAL, UNTOUCHED DataFrame
        return df
 
    

    # Prepares export by extracting columns in Pydantic schema
    def _prepare_to_export(self, df):
        """Saves ONLY the columns defined in the active Pydantic schema."""
        print(f"\nPreparing to export baseline data...")
        
        # 1. Identify which rulebook is active for this building
        version_key = self.config.get('pipeline_settings', {}).get('schema_version', 'v1')
        SchemaClass = SCHEMA_REGISTRY.get(version_key)
        
        # 2. Extract the exact column names directly from the Pydantic class
        # (Assuming you are using Pydantic V2. If V1, use SchemaClass.__fields__.keys() )
        schema_columns = list(SchemaClass.model_fields.keys())
        
        # 3. Filter the DataFrame
        # We use a list comprehension to keep only columns that exist in BOTH 
        # the schema and the dataframe (prevents errors if an Optional column is missing)
        export_columns = [col for col in schema_columns if col in df.columns]
        clean_export_df = df[export_columns]
        
        return clean_export_df
    

    def _save_dataset(self, df: pd.DataFrame, unit_id: str):
        """
        Dynamically names and exports a processed DataFrame to the designated output directory.
        """
        # 1. Ensure the target directory exists (e.g., data/processed/base_features/)
        os.makedirs(self.output_dir, exist_ok=True)
    
        # 2. Grab the building name from your YAML config (Defaults to 'Unknown' if missing)
        # Based on your bms.yaml, this will pull "BMS"
        building_name = self.config.get('building_metadata', {}).get('name', 'Unknown_Building')
    
        # 3. Clean up the unit_id for safe filenames (e.g., "RTU O26" -> "RTU_O26")
        clean_unit_id = str(unit_id).replace(" ", "_")

        # 4. Extract the original file name ---
        # e.g., turns "data/raw/LBNL_Dataset.csv" into "LBNL_Dataset"
        original_filename = os.path.splitext(os.path.basename(self.raw_data_path))[0]
    
        # 5. Construct the dynamic filename
        if clean_unit_id == "default_unit":
            # For standard datasets (like LBNL) that weren't split
            filename = f"{original_filename}_processed.csv"
        else:
            # For split datasets (like your BMS data)
            filename = f"{building_name}_{clean_unit_id}_processed.csv"
        
        # 6. Build the final absolute path
        output_path = os.path.join(self.output_dir, filename)
    
        # 7. Export the CSV (dropping the pandas index)
        df.to_csv(output_path, index=False)
    
        print(f"    💾 [Export] Saved {clean_unit_id} to: {output_path}")


    # Runs all the functions above 
    def run(self):
        """Executes the end-to-end preprocessing pipeline."""
        print(f"Starting pipeline for {self.raw_data_path}")
        
        # 1. Ingest (Returns a dict: {'default_unit': df} OR {'RTU_1': df1, ...})
        datasets = self.ingest_and_translate()

        # 2. Route each individual dataset through the rest of the pipeline
        for unit_id, df in datasets.items():
            print(f"  -> Processing data for: {unit_id}")
            
            try:
                # Step 2: Light Transformations (Timestamps, Strings, Math)
                df = self.execute_light_transformations(df)

                # Step 3: Additional Columns added (Staging, Merging)
                df = self.additional_baseline_columns(df, unit_id)

                # Step 4: Gatekeeping
                self.validate(df)

                # 5. Execute specific formatting actions
                df = self._prepare_to_export(df)
                
                # 6. Strictly handle the dynamic naming and writing to disk
                self._save_dataset(df, unit_id)

                self.baseline_preprocesseed = True

            except Exception as e:
                print(f"  -> Pipeline failed for {unit_id}: {e}")
                # Continue processing other RTUs even if one fails validation
                continue 
                
            print("Pipeline execution complete.")



if __name__ == "__main__":
    # 1. Point strictly to the single-source-of-truth instruction manual
    test_config = "configs/Cesar/run_preprocessing.yaml" 
    
    # 2. Pass ONLY the config file. The class handles the rest.
    pipeline = BasePipeline(config_path=test_config)
    pipeline.run()