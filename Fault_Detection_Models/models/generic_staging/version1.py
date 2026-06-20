import pandas as pd
import numpy as np
import yaml
import json
import os
import argparse
from catboost import CatBoostClassifier
from catboost import Pool

class FaultDetectionModel:
    def __init__(self, config_path):
        # config path pulls the yaml configuration
        self.config = self._load_config(config_path)

        # raw path
        self.weights_path = self.config['Fault_Detection_routing']['model_input_data_path']
        self.processed_data_path = self.config['Fault_Detection_routing']['processed_data_path']
        # output_dir pulls up output csv path
        self.output_dir = self.config['Fault_Detection_routing']['model_output_dir']
        # Optional: target RTUs to run the model on (if None, runs on all available RTUs in the dataset)
        self.target_rtus = self.config['Fault_Detection_routing'].get('target_rtus', None)

    # Loads the YAML translator (e.g., bms.yaml)
    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)
    
    def _import_catboost_weights(self):
        """Loads the trained CatBoost weights from the mounted models directory."""
        # 1. Instantiate an empty CatBoostClassifier
        self.model = CatBoostClassifier()
        
        # 2. Load the model
        try:
            self.model.load_model(self.weights_path)
            print(f"Successfully loaded CatBoost weights from {self.weights_path}")
        except Exception as e:
            print(f"Error loading model weights. Ensure the file exists and is a valid CatBoost model. Details: {e}")
            raise
    
    # ingest data
    def _ingest_data(self, target_rtus=None):
        """
        Reads the preprocessed CSV data and splits it by RTU.
        
        Args:
            target_rtus (list, optional): A list of specific rtu_ids to load. 
                                          If None, loads all RTUs in the dataset.
        Returns:
            dict: A dictionary mapping {rtu_id: DataFrame}
        """
        try:
            # 1. Load the raw DataFrame
            df = pd.read_csv(self.processed_data_path)
            
            # Ensure the index is a datetime object for your event extraction logic
            if 'datetime' in df.columns:
                df['datetime'] = pd.to_datetime(df['datetime'])
                df.set_index('datetime', inplace=True)
                df.sort_index(inplace=True)
            
            # 2. Fallback for single-unit datasets with no ID column
            if 'rtu_id' not in df.columns:
                print(f"No 'rtu_id' column found. Assuming single RTU dataset.")
                return {"default_rtu": df}
            
            # 3. Filter to specific RTUs if requested by the Architect/Agent
            if target_rtus is not None:
                df = df[df['rtu_id'].isin(target_rtus)]
                
            # 4. Split the dataframe into a dictionary keyed by rtu_id
            # This is highly optimized Pandas grouping
            rtu_dict = {str(rtu_id): rtu_df for rtu_id, rtu_df in df.groupby('rtu_id')}
            
            print(f"Successfully loaded and split data for {len(rtu_dict)} RTUs from {self.processed_data_path}")
            return rtu_dict
            
        except Exception as e:
            print(f"Error loading processed data. Ensure the file exists and is a valid CSV. Details: {e}")
            raise
    

    def _run_predictions(self, df):
        """Runs the student model inference on the preprocessed dataframe."""
        # 1. Ask CatBoost for the exact list of features it was trained on
        trained_features = self.model.feature_names_
        
        # 2. Filter the incoming dataframe to ONLY include those exact columns
        # This completely ignores datetime, 'Q1' tags, or any other unexpected columns
        X = df[trained_features]
        
        # 3. Generate categorical predictions (0, 0.67, 1)
        print("Running CatBoost predictions on staging data...")
        df['prediction'] = self.model.predict(X).flatten()
        
        # 4. Extract confidence probabilities for the LLM payload
        # predict_proba returns a matrix of all class probabilities. 
        # We extract the max value representing the model's confidence in its chosen label.
        probabilities = self.model.predict_proba(X)
        df['confidence'] = probabilities.max(axis=1)
        
        print("Predictions and confidence scores successfully attached.")
        
        # Return both the full df (for SciPy stats/grouping) and X (for SHAP values)
        return df, X


    def extract_fault_events(self, df, prediction_col='prediction', confidence_threshold=0.67, max_gap_hours=2, min_duration_hours=3):
        """
        Parses 1-hour resolution time-series predictions into discrete, Agent-ready events.
        Assumes the DataFrame index is a Pandas DatetimeIndex.
        """
        # 1. THE TRIGGER: Isolate timestamps where confidence meets your threshold
        is_fault = (df[prediction_col] == 'Staging') & (df['confidence'] >= confidence_threshold)
        fault_times = df[is_fault].index.to_series()
    
        if fault_times.empty:
            return []

        # 2. GAP TOLERANCE: Calculate time between consecutive fault flags
        # If the gap exceeds your tolerance (e.g., > 2 hours), it triggers a new event boundary
        time_gaps = fault_times.diff()
        is_new_event = time_gaps > pd.Timedelta(hours=max_gap_hours)
    
        # Assign a unique integer ID to each bridged block
        event_ids = is_new_event.cumsum()
    
        # Group the timestamps by their new event ID
        grouped_events = fault_times.groupby(event_ids)
    
        valid_events = []
    
        # 3. MINIMUM DURATION (PRUNING): Evaluate and format each bridged block
        for event_id, timestamps in grouped_events:
            start_time = timestamps.min()
            end_time = timestamps.max()
        
            # Calculate duration. Since 1 row = 1 hour, an event from 12:00 to 14:00 
            # covers 3 distinct hours of data (12, 13, and 14).
            duration_hours = (end_time - start_time).total_seconds() / 3600 + 1
        
            if duration_hours >= min_duration_hours:
                valid_events.append({
                    "event_id": f"EVT-{(int(event_id) + 100)}", # Padding ID for cleaner JSON
                    "temporal_boundaries": {
                        "start_time": start_time.isoformat(),
                        "end_time": end_time.isoformat(),
                        "total_duration_hours": int(duration_hours)
                    }
                })
            
        return valid_events


    def add_rtu_id_to_events(self, unit_events, rtu_id):
        """
        Attaches the specific RTU ID to a list of extracted fault events.
        """
        for event in unit_events:
            event['rtu_id'] = str(rtu_id)
        
        return unit_events


    def _c_to_f(self, val):
        """Helper to convert Celsius to Fahrenheit safely."""
        return round((val * 1.8) + 32, 1) if pd.notna(val) else None

    def _get_oat_stats(self, event_df):
        """Extracts Outside Air Temp stats."""
        mean_c = event_df['outside_air_temp'].mean()
        return {"outside_air_temp_mean_F": self._c_to_f(mean_c)}

    def _get_sat_stats(self, event_df):
        """Extracts Supply Air Temp stats."""
        stats = event_df['supply_air_temp'].agg(['mean', 'min', 'max'])
        return {
            "supply_air_temp_mean_F": self._c_to_f(stats.get('mean')),
            "supply_air_temp_min_F": self._c_to_f(stats.get('min')),
            "supply_air_temp_max_F": self._c_to_f(stats.get('max'))
        }

    def _get_zone_temp_stats(self, event_df):
        """Extracts Zone Temp stats."""
        stats = event_df['zone_temp'].agg(['mean', 'max'])
        return {
            "zone_temp_mean_F": self._c_to_f(stats.get('mean')),
            "zone_temp_max_F": self._c_to_f(stats.get('max'))
        }

    def _get_humidity_stats(self, event_df):
        """Extracts Outside Humidity stats."""
        mean_hum = event_df['outside_humidity'].mean()
        return {"outside_humidity_mean_pct": round(mean_hum, 1) if pd.notna(mean_hum) else None}
    

    def _get_stage_activity_stats(self, event_df, total_duration_hours):
       """Extracts duration, percentage, and pattern for Stage 1 and Stage 2 activity."""
       
       # Safely check if columns exist, defaulting to 0 if they don't
       if 'stage_1_active' in event_df.columns and 'stage_2_active' in event_df.columns:
           # Summing boolean True values gives us the total hours (since 1 row = 1 hour)
           stage_1_hours = int(event_df['stage_1_active'].fillna(False).sum())
           stage_2_hours = int(event_df['stage_2_active'].fillna(False).sum())
       else:
           stage_1_hours, stage_2_hours = 0, 0

       # Calculate percentages safely
       if total_duration_hours > 0:
           stage_1_pct = round((stage_1_hours / total_duration_hours) * 100, 1)
           stage_2_pct = round((stage_2_hours / total_duration_hours) * 100, 1)
       else:
           stage_1_pct, stage_2_pct = 0.0, 0.0

       # Determine the behavior pattern string
       if stage_1_hours == 0 and stage_2_hours == 0:
           pattern = "Neither Stage 1 nor Stage 2 were active."
       elif stage_1_hours > 0 and stage_2_hours == 0:
           pattern = "Stage 1 was active, but Stage 2 was not observed."
       elif stage_1_hours > 0 and stage_2_hours == stage_1_hours:
           pattern = "Both Stage 1 and Stage 2 were concurrently active for the observed duration."
       elif stage_1_hours > 0 and stage_2_hours > 0:
           pattern = f"Stage 1 was active. Stage 2 was also active for a portion ({stage_2_pct}%) of the time."
       else:
           pattern = "Unknown operating pattern."

       return {
           "stage_1_activated": stage_1_hours > 0,
           "stage_1_active_hours": stage_1_hours,
           "stage_1_active_pct": stage_1_pct,
           "stage_2_activated": stage_2_hours > 0,
           "stage_2_active_hours": stage_2_hours,
           "stage_2_active_pct": stage_2_pct,
           "stage_pattern": pattern
       }
    

    def _get_model_reasoning(self, event_x):
        """
        Extracts SHAP values from the CatBoost student model to determine 
        which engineered features drove the staging fault prediction.
        """
        if event_x.empty:
            return []
            
        feature_names = event_x.columns.tolist()
        
        # 1. Wrap the event feature matrix in a CatBoost Pool
        event_pool = Pool(event_x)
        
        # 2. Extract SHAP values
        shap_values = self.model.get_feature_importance(
        data=event_pool,
        type='ShapValues'
        )

        # Dynamically find exactly which class index corresponds to "Staging"
        staging_idx = list(self.model.classes_).index('Staging')

        # Slice out ALL samples (axis 0), JUST the Staging class (axis 1), 
        # and drop the final base value column (axis 2)
        feature_shaps = shap_values[:, staging_idx, :-1]

        # 3. Calculate the magnitude and direction of each feature's impact
        # NOW feature_shaps is perfectly 2D (n_samples, n_features). 
        # Your mean(axis=0) will work exactly as intended!
        mean_absolute_impact = np.abs(feature_shaps).mean(axis=0)
        mean_directional_impact = feature_shaps.mean(axis=0)
        
        # 4. Rank features by their absolute impact
        ranked_indices = np.argsort(mean_absolute_impact)[::-1]
        
        top_reasons = []
        
        # Since you only use 4 engineered features, grabbing the top 2 or 3 gives the 
        # Gen AI Workflow Architect exactly what it needs without token bloat.
        for i in ranked_indices[:4]:
            # Positive mean impact means it drove the model toward the "Staging" label
            impact_direction = "Increased fault probability" if mean_directional_impact[i] > 0 else "Decreased fault probability"
            
            top_reasons.append({
                "feature": str(feature_names[i]),
                "impact_direction": impact_direction,
                "relative_weight": round(float(mean_absolute_impact[i]), 3) # Cast to float for safe JSON export
            })
            
        return top_reasons


    def enrich_events_with_stats(self, rtu_df, unit_events, X_matrix):
        """
        Loops through events, slices the RTU dataframe by the event's start/end time, 
        and calls modular sensor functions to build the statistical payload.
        """
        enriched_events = []
        
        for event in unit_events:
            # Extract boundaries
            start_time = event["temporal_boundaries"]["start_time"]
            end_time = event["temporal_boundaries"]["end_time"]
            
            # Slice the dataframe to just this event's window
            event_df = rtu_df.loc[start_time:end_time]

            # total duration in hours (used for percentage calculations in the stage activity function)
            total_duration = event["temporal_boundaries"]["total_duration_hours"]
            
            # Initialize the vital signs dictionary
            vital_signs = {}
            
            # Only calculate if the slice actually contains data
            if not event_df.empty:
                vital_signs.update(self._get_oat_stats(event_df))
                vital_signs.update(self._get_sat_stats(event_df))
                vital_signs.update(self._get_zone_temp_stats(event_df))
                vital_signs.update(self._get_humidity_stats(event_df))
                vital_signs.update(self._get_stage_activity_stats(event_df, total_duration))
            
            # Attach the vital signs to the event payload
            event["raw_sensor_vital_signs"] = vital_signs

            # ---  Model Reasoning (CatBoost SHAP) ---
            # Slice the pure feature matrix (X) to match the exact same duration
            event_x_slice = X_matrix.loc[start_time:end_time]
            
            # Extract the SHAP values and attach them to the payload
            event["catboost_model_reasoning"] = {
                "top_prediction_drivers": self._get_model_reasoning(event_x_slice)
            }

            enriched_events.append(event)
            
        return enriched_events
    


    def _save_rtu_summary_json(self, rtu_events, rtu_id):
        """
        Exports the enriched fault events for a single RTU to a dedicated JSON file.
        """
        # If there are no faults, don't clutter the directory with empty files
        if not rtu_events:
            print(f"No fault events found for {rtu_id}. Skipping JSON export.")
            return

        # Define the output directory (falls back to your Docker volume path)
        output_dir = self.output_dir
        
        # Ensure the directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Format the filename: e.g., RTU_001_summary.json
        file_path = os.path.join(output_dir, f"{rtu_id}_summary.json")
        
        try:
            with open(file_path, 'w') as f:
                json.dump(rtu_events, f, indent=2)
            print(f"Successfully exported {len(rtu_events)} events to {file_path}")
        except Exception as e:
            print(f"Failed to export JSON for {rtu_id}. Details: {e}")

    
    def run(self):
        # 1. Load the model weights once
        self._import_catboost_weights()

        # 2. Load the preprocessed data (returns dictionary: {rtu_id: DataFrame})
        rtu_data_dict = self._ingest_data(target_rtus=self.target_rtus)

        all_system_events = []

        # 3. Process each RTU independently
        for rtu_id, rtu_df in rtu_data_dict.items():
            print(f"--- Processing RTU: {rtu_id} ---")
            
            # Run predictions on just this single unit's data
            df_with_predictions, X = self._run_predictions(rtu_df)

            # Extract fault events for this specific unit
            unit_events = self.extract_fault_events(df_with_predictions)

            # Tag every event with the correct RTU ID before adding to the master list
            unit_events = self.add_rtu_id_to_events(unit_events, rtu_id)

            # Enrich each event with vital sign stats calculated from the raw sensor data during the event window
            enriched_events = self.enrich_events_with_stats(rtu_df, unit_events, X)

            # Save a JSON summary for this RTU's events (optional but recommended for debugging/validation)
            self._save_rtu_summary_json(enriched_events, rtu_id)


            all_system_events.extend(enriched_events)
        
        print(f"Total fault events extracted across all RTUs: {len(all_system_events)}")
        
        # 4. Handoff to the Agent
        # self._save_rtu_summary_json(all_system_events)  <-- highly recommend adding a method for this
        
        return all_system_events



if __name__ == "__main__":
    # Set up argparse to catch the --config flag from the orchestrator
    parser = argparse.ArgumentParser(description="CatBoost Fault Detection Model")
    parser.add_argument("--config", required=True, help="Path to your YAML configuration file")
    args = parser.parse_args()

    # Pass the caught path directly into the model
    model = FaultDetectionModel(args.config)
    model.run()

