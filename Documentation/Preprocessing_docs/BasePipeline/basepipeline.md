# BasePipeline Operations Guide

[cite_start]The `BasePipeline` class is a systematic data processing tool designed to ingest, clean, validate, and export building management system (BMS) datasets[cite: 8, 25, 65, 104, 135]. [cite_start]It relies heavily on a YAML configuration file to dictate behavior and Pydantic schemas to enforce data integrity[cite: 19, 102, 108, 192, 220].

---

## ⚙️ How the Processing Pipeline Works

[cite_start]The pipeline acts as a "conveyor belt" executing a series of sequential operations via the `run()` method[cite: 164, 165].

### 1. Initialization and Ingestion
* [cite_start]**Initialization**: The pipeline initializes by loading a YAML configuration file and setting the input and output directories[cite: 10, 12, 14, 16].
* [cite_start]**Translation**: It reads the raw CSV file[cite: 26]. [cite_start]It then renames the raw facility-specific column names into standardized names defined by the YAML `column_mapping` dictionary[cite: 27, 28, 197].

### 2. Light Transformations
[cite_start]This stage cleans and standardizes the core data[cite: 65, 168]:
* [cite_start]**Timestamp Cleaning (Always applied)**: Converts datetime strings to standard datetime objects[cite: 31, 39]. [cite_start]It cleans up residual text characters and spaces, floors the time to the nearest 1-hour interval, and aggregates any resulting duplicate rows by taking the mean of the sensors[cite: 35, 37, 40, 43].
* [cite_start]**String Stripping (Conditional)**: If the `requires_strip_and_cast` flag is active, it searches for and removes "°F" and "%" symbols from the data, converting the resulting values into floats[cite: 53, 54, 55, 72].
* [cite_start]**Temperature Conversion (Conditional)**: If `requires_F_to_C` is active, it converts Fahrenheit values to Celsius and rounds them to one decimal place[cite: 59, 61, 62, 74].

### 3. Additional Baseline Columns
* [cite_start]**Staging Logic (Conditional)**: If the `requires_stg_conversion` flag is active, it evaluates the `staging_status` float value[cite: 79, 89]. It generates new binary boolean columns: `stage_1_active` (true if >= 0.66) and `stage_2_active` (true if > 0.99)[cite: 81, 83].

### 4. Validation (Gatekeeping)
* [cite_start]**Passive Audit**: The pipeline uses Pydantic schemas (e.g., V1 or V2) to audit the dataset for physical boundary violations[cite: 102, 105, 113]. [cite_start]For example, ensuring supply air temperature stays between -10.0 and 50.0[cite: 231, 250].
* [cite_start]**Reporting**: It replaces NaNs with None for Pydantic's validation and prints alerts if physical outliers are found (e.g., impossible temperatures)[cite: 110, 122, 125]. [cite_start]It preserves the original dataframe without modifying it during this step[cite: 105, 130].

### 5. Exporting
* [cite_start]**Schema Filtering**: The pipeline filters the dataframe to include *only* the columns explicitly defined in the active Pydantic schema[cite: 136, 147, 148].
* [cite_start]**Saving**: It generates a new filename by appending `_processed.csv` to the original filename[cite: 155]. [cite_start]It ensures the output directory exists and saves the cleaned dataset[cite: 159, 160].

---

## 🛠️ Configuration (YAML)

[cite_start]To operate the pipeline, you must configure a YAML file (e.g., `lbnl_field.yaml`)[cite: 193]. This acts as the brain of the pipeline:

* [cite_start]**`column_mapping`**: A dictionary where the key is the raw column name and the value is the standardized name (e.g., `"ZA_TEMP": "zone_temp"`)[cite: 197, 199].
* **`pipeline_settings`**: Contains boolean flags that trigger specific transformations[cite: 204]:
    * `requires_strip_and_cast`: Set to `true` or `false`[cite: 211].
    * [cite_start]`requires_F_to_C`: Set to `true` or `false`[cite: 213].
    * `requires_stg_conversion`: Set to `true` or `false`[cite: 215].
    * [cite_start]`schema_version`: Dictates which validation rulebook to use (e.g., `"v1"` or `"v2"`)[cite: 218].

---

## 🚀 How to Operate the Pipeline

[cite_start]You can run the entire pipeline with a few lines of code by instantiating the `BasePipeline` class with your desired paths and calling the `run()` method[cite: 183, 184].

### Example Execution Script:
```python
from src.pipeline import BasePipeline # Assuming the file is named pipeline.py

if __name__ == "__main__":
    # 1. Setup paths to your configuration and data
    test_config = "configs/lbnl_field.yaml"
    test_data = "data/raw_csv/Field_RTU/Site1_Unfaulted.csv"
    test_output = "data/processed/interim/"
    
    # 2. Instantiate the pipeline
    pipeline = BasePipeline(
        config_path=test_config, 
        raw_data_path=test_data, 
        output_dir=test_output
    )
    
    # 3. Run the conveyor belt
    pipeline.run()