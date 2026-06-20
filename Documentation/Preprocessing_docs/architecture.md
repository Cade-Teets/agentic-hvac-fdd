***

# Preprocessing Pipeline Architecture

## High-Level Overview
The Preprocessing microservice is designed as a standalone, containerized Data Integration Hub. Its primary function is to ingest unstandardized, high-frequency Building Management System (BMS) data from multiple disparate facilities, enforce strict physical data constraints, enrich the data with asynchronous external sources (like weather), and inject labels for downstream semi-supervised learning models.

By entirely decoupling the translation rules (`configs/`) and validation rules (`src/schemas/`) from the execution logic (`src/core/`), the pipeline achieves infinite horizontal scalability for new building datasets without requiring modifications to the core Python codebase.

---

## Component Breakdown

### 1. `configs/`
**Purpose:** Stores configuration dictionaries mapping raw, facility-specific sensor names to our standardized internal ontology, and dictates which specific pydantic schema each particular dataset must adhere to during preprocessing.
* **Example Files:** `bms.yaml`, `lbnl_field.yaml`
* **Architectural Decision:** We separate translation maps into YAML files rather than hardcoding them into Python logic. This prevents "If/Else" bloat and allows the team to onboard new datasets instantly. The core pipeline is blind to the data's origin; it simply pairs the raw CSV with its designated YAML dictionary.

### 2. `src/schemas/` 
**Purpose:** Acts as the physical gatekeeper for the pipeline, defining exactly what a valid row of HVAC data looks like.
* **Key File:** `data_schema.py`
* **Architectural Decision:** We utilize Pydantic to enforce strict type-checking and physical constraints (e.g., ensuring `supply_air_temp` is a float between -50°F and 150°F). If a sensor fails and reports garbage data, Pydantic immediately halts the pipeline, preventing data corruption from leaking into our XGBoost models. Sensors marked as `Optional`, so that NaN values are allowed to pass through.

### 3. `src/core/`
**Purpose:** The central execution engine of the microservice. 
* **Key File:** `base_pipeline.py`
* **Architectural Decision:** Iterates through all raw datasets, applies the respective YAML translator, enforces the Pydantic schema. It also should manage the complex alignment of asynchronous external data (e.g., hourly weather data) into our high-frequency BMS data using `pd.merge_asof()`.

### 4. `src/advanced_features/` 
**Purpose:** Handles all data transformations required specifically for machine learning, distinct from standard data cleaning.
* **Example File:** `generic_staging_model_v1.py`
* **Architectural Decision:** We separate feature engineering.

### 5. `src/transform`
**Purpose:** Splits the data and performs quantile scaling.
* **Example File:** `final_prep.py`
* **Architectural Decision:** We separate data splitting and quantile scaling to finalize the exporting process.

### 6. Infrastructure & Environment
**Purpose:** Guarantees parity between development environments and production execution.
* **`Dockerfile`:** The immutable blueprint for our execution environment, built on `python:3.10-slim` to minimize attack surface, reduce cloud computing costs, and accelerate build times.
* **`requirements.txt`:** Locks exact library versions (Pandas, Pydantic, PyYAML, Scikit-learn) to prevent dependency drift.