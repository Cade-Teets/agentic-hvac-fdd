import numpy as np
import yaml
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer


class Split:
    def __init__(self, config_path):
        self.config = self._load_config(config_path)
        self.raw_data_path = self.config['data_routing']['advanced_features_data_path']
        self.output_dir = self.config['data_routing']['completed_data_output_dir']


    def _load_config(self, path):
        with open(path, 'r') as f:
            return yaml.safe_load(f)


    def ingest_data(self):
        """Reads the raw CSV data into DataFrames."""
        
        # Construct file paths based on the raw_data_path from the config
        bms_path = os.path.join(self.raw_data_path, 'BMS.csv_processed.csv')
        field_staging_path = os.path.join(self.raw_data_path, 'Field_Staging.csv_processed.csv')
        field_unfaulted_path = os.path.join(self.raw_data_path, 'Field_Unfaulted.csv_processed.csv')
        sim_unfaulted_path = os.path.join(self.raw_data_path, 'Sim_Unfaulted.csv_processed.csv')
        sim_

        # Ingest datasets
        # parse_dates is crucial here for your upcoming chronological splitting
        self.bms_df = pd.read_csv(bms_path, parse_dates=['datetime']) 
        self.field_staging_df = pd.read_csv(field_staging_path, parse_dates=['datetime'])
        self.field_unfaulted_df = pd.read_csv(field_unfaulted_path, parse_dates=['datetime'])

        # Optional: Print statements to verify ingestion shapes during development
        print(f"Successfully ingested BMS data: {self.bms_df.shape}")
        print(f"Successfully ingested Field Staging data: {self.field_staging_df.shape}")
        print(f"Successfully ingested Field Unfaulted data: {self.field_unfaulted_df.shape}")
        
        return self.bms_df, self.field_staging_df, self.field_unfaulted_df


    def split_data(self, train_size=0.7, val_size=0.15, target_col='label'):
        """
        Randomly splits the combined field data while balancing the target labels (stratified split).
        Keeps features and labels in the same DataFrame.
        """

        # 1. Ensure the target column exists (if not already mapped)
        # We can just enforce that 'target_col' maps to the existing 'label' 
        if target_col not in self.field_staging_df.columns:
            self.field_staging_df[target_col] = 1
            self.field_unfaulted_df[target_col] = 0

        # 2. Combine the datasets
        # We no longer sort by 'datetime' because we want a random shuffle
        full_df = pd.concat([self.field_staging_df, self.field_unfaulted_df])

        # 3. Split Training vs. (Validation + Test) using Stratification
        # stratify=full_df[target_col] ensures the 0/1 ratio is mathematically matched
        train, temp = train_test_split(
            full_df, 
            train_size=train_size, 
            stratify=full_df[target_col],
            random_state=42  # Locks the random seed so your splits are reproducible
        )

        # 4. Split the remaining data into Val and Test
        val_ratio = val_size / (1 - train_size)
        val, test = train_test_split(
            temp, 
            train_size=val_ratio, 
            stratify=temp[target_col],
            random_state=42
        )

        # 5. Store and Reset indices
        # This ensures each set starts at 0 for a clean export
        self.train_df = train.reset_index(drop=True)
        self.val_df = val.reset_index(drop=True)
        self.test_df = test.reset_index(drop=True)

        print(f"Stratified split complete. Train: {len(self.train_df)}, Val: {len(self.val_df)}, Test: {len(self.test_df)}")
        return self.train_df, self.val_df, self.test_df
    

    def apply_quantile_transform(self, feature_cols):
        """
        Applies Quantile Transformation without data leakage.
        Adds '_scaled' columns to all datasets but DOES NOT drop any original columns.
        """
        from sklearn.preprocessing import QuantileTransformer
        
        scaled_features = [f"{col}_scaled" for col in feature_cols]

        # ---------------------------------------------------------
        # 1. FIELD DATA: Fit on Train, Transform Train/Val/Test
        # ---------------------------------------------------------
        qt_field = QuantileTransformer(n_quantiles=min(1000, len(self.train_df)))
        qt_field.fit(self.train_df[feature_cols])

        def apply_transform(df):
            df_transformed = df.copy()
            df_transformed[scaled_features] = qt_field.transform(df_transformed[feature_cols])
            return df_transformed

        self.train_df = apply_transform(self.train_df)
        self.val_df = apply_transform(self.val_df)
        self.test_df = apply_transform(self.test_df)

        # ---------------------------------------------------------
        # 2. BMS DATA: Fit & Transform per RTU
        # ---------------------------------------------------------
        def fit_transform_bms(df_subset):
            qt_bms = QuantileTransformer(n_quantiles=min(1000, len(df_subset)))
            df_transformed = df_subset.copy()
            df_transformed[scaled_features] = qt_bms.fit_transform(df_transformed[feature_cols])
            return df_transformed

        self.bms_df = self.bms_df.groupby('rtu_id', group_keys=False).apply(fit_transform_bms)

        print("Successfully applied Quantile Transformation (No columns dropped).")
        return self.bms_df, self.train_df, self.val_df, self.test_df

    
    def final_field_features(self, feature_cols):
        """
        Drops the raw unscaled feature columns from the field datasets (Train/Val/Test).
        Preserves the new '_scaled' features, 'datetime', and 'label'.
        BMS data remains untouched.
        """
        # drop() with errors='ignore' ensures it won't crash if a column was already removed
        self.train_df = self.train_df[feature_cols]
        self.val_df = self.val_df[feature_cols]
        self.test_df = self.test_df[feature_cols]

        print("Feature reduction complete. Raw features removed from Train/Val/Test.")
        return self.train_df, self.val_df, self.test_df


    def export_data(self, target_col='label'):
        """
        Exports the split DataFrames to their respective subfolders.
        Reorders columns to place the target label first
        """
        import os

        # 1. Define the subfolder paths based on your generic_staging structure
        paths = {
            "train": os.path.join(self.output_dir, 'train'),
            "validation": os.path.join(self.output_dir, 'validation'),
            "test": os.path.join(self.output_dir, 'test'),
            "unlabeled_bms": os.path.join(self.output_dir, 'unlabeled_bms')
        }

        # 2. Ensure all subfolders exist
        for path in paths.values():
            os.makedirs(path, exist_ok=True)

        # Helper function to prep and save the field data
        def save_set(df, folder_name, filename):
            # Drop the non-predictive datetime metadata
            prep_df = df
            
            # Reorder so the label is the first column 
            cols = [target_col] + [col for col in prep_df.columns if col != target_col]
            prep_df = prep_df[cols]
            
            # Save to CSV without the pandas index
            out_path = os.path.join(paths[folder_name], filename)
            prep_df.to_csv(out_path, index=False)
            print(f"Exported: {out_path}")

        # 3. Export the labeled splits
        save_set(self.train_df, "train", "train.csv")
        save_set(self.val_df, "validation", "validation.csv")
        save_set(self.test_df, "test", "test.csv")

        # 4. Export the unlabeled BMS baseline 
        # We keep all metadata here (like rtu_id and datetime) as it is for reference/inference
        bms_out_path = os.path.join(paths["unlabeled_bms"], "bms.csv")
        self.bms_df.to_csv(bms_out_path, index=False)
        print(f"Exported: {bms_out_path}")
        
        print("\nAll datasets successfully exported to staging.")



    def run(self):
        """Runs the full transformation and splitting pipeline."""

        # 1. Ingest data
        self.ingest_data()
        # 2. Split the data into train/val/test sets
        self.split_data()
        # 3. Apply transformations (e.g., quantile scaling)
        self.apply_quantile_transform(feature_cols=self.config['transform_settings']['quantile_transform_features'])
        # 4. Reduce features by dropping the raw unscaled columns from the field datasets
        self.final_field_features(feature_cols=self.config['transform_settings']['final_field_features'])
        # 4. Export the data to the completed_data_output_dir
        self.export_data()

        
if __name__ == "__main__":
    # Example usage
    test_config = "configs/Cesar/run.yaml"
    pipeline = Split(config_path=test_config)
    pipeline.run()