# Amazon Capstone: Agentic AI for HVAC Fault Detection & Diagnostics (FDD)

This repository contains the end-to-end pipeline for an Agentic AI system designed to detect and diagnose faults in HVAC systems. Using high-resolution data from the Amazon BMS (Building Management System) and LBNL datasets, this system automates the path from raw sensor logs to actionable engineering insights.

---

## 🏗️ Repository Structure

The project follows a **"Control Plane vs. Execution Plane"** architecture. Specialized tasks are isolated in Docker containers and coordinated by a central orchestrator.

### Core Modules
* **`/HVAC_Diagnostic_Agent`**: The GenAI layer. Contains the prompt contexts, tool configurations, and code logic executing the Claude-powered diagnostic agent inside the `llm-inference-engine` container.
* **`/Fault_Detection_Models`**: High-performance ML classifiers (e.g., CatBoost) used to process raw building management dataset streams and output targeted fault staging and charge fault events.
* **`/Preprocessing`**: Standardizes diverse sensor data formats, running data-cleaning pipelines to prepare inputs uniformly for downstream core components. Currently this pipeline is not automated via scripts and must be run via Bash Scripts
* **`/Forecasting`**: Contains predictive modeling scripts focused on analyzing long-term building loads and energy consumption metrics.

### Infrastructure & Orchestration
* **`run_pipeline.py`**: The central pipeline orchestrator. Manages end-to-end step sequencing (`sync`, `preprocess`, `models`, `agent`), securely bridging local directories and AWS credentials down into runtime containers.
* **`start_demo.sh`**: A master bash script that launches the end-to-end automation workflow—running the full backend machine learning and agent pipeline before automatically spinning up the web interface.
* **`/configs`**: Contains the single-source-of-truth YAML configuration files that dictate hyperparameters, feature paths, and routing flags for pipeline executions.
* **`/S3_Staging`**: A local directory acting as a staging ground that mirrors the project's AWS S3 bucket architecture. All code components read from and write to this path using relative positioning.

### User Interface & Environment
* **`/UI` & `display_bms.py`**: A front-end Streamlit application that parses exported JSON fault summaries and visualizes comprehensive diagnostic reports for field technicians.
* **`.devcontainer/`**: A standardized VS Code remote container development profile utilized across the team to maintain environment parity, tooling paths, and extension syncs.
* **`/Documentation`**: Detailed technical specs, onboarding notes, and system architectural diagrams.

---

## 🚀 Getting Started (Team Onboarding)

Follow these steps to set up your local development environment.

### 1. Prerequisites
* Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
* Install [VS Code](https://code.visualstudio.com/).
* Install the VS Code **Dev Containers** extension.
* Ensure you have access to the Amazon Capstone AWS SSO portal.

### 2. Launch the Control Plane
1. Open the project folder in VS Code.
2. When prompted, click **"Reopen in Container"** (or use the Command Palette: `Dev Containers: Rebuild and Reopen in Container`).
3. Wait for the build to finish. Your terminal will now have the AWS CLI v2 and all Python dependencies pre-configured natively.

### 3. Authenticate with AWS (12-Hour Session)
We do not use `.env` files, Access Keys, or Secret Keys. Our orchestrator script handles the modern AWS CLI login flow. 

At the start of your work session, run this clean command in your terminal:
`python run_pipeline.py --step login`

**Instructions:**
1. The script will generate a specific **URL**.
2. Open the URL in your browser and sign in.
3. When the browser says "Success," your terminal is unlocked for the next 12 hours. The underlying AWS SDK will automatically refresh your temporary credentials in the background for *all* services—meaning both our `BedrockAPI` class and standard `aws s3 sync` commands are handled invisibly.

### 4. Sync Data 
Our pipeline enforces a strict **one-way data flow** (Read-Only from S3) to protect the master dataset from accidental overwrites. 

Once authenticated, use your specific configuration file to interact with the environment:

**Pull the latest data from the cloud (perfect mirror into local S3_Staging/):**
`python run_pipeline.py --step sync --config configs/sync.yaml`

> **Note on Syncing:** By default, the `sync` step mirrors the entire S3 bucket. To download only specific lab-labeled fault files without downloading gigabytes of other data, set `specify: True` in your `config.yaml` and list the exact target paths under `paths:`. By default sync.yaml is available as an example.


### 5. Run the Standardized Diagnostic Agent and integrated Fault Detection (ML)

> The updated code improved from a static prompt pipeline into a self-contained, lightweight Claude-assisted diagnostic agent. The old version mainly attached event JSON to a reusable prompt. The new version validates the event, analyzes sensor patterns, selects the correct diagnostic example, builds an event-specific prompt, sends it to Claude, and evaluates the final report for format and safe wording.

A new self-contained diagnostic agent (`HVAC_Diagnostic_Agent/`) was added to replace the original prompt-file-based approach. The agent satisfies all four agentic AI criteria: autonomy, tool use, reasoning and planning, and memory.


**One-click demo — runs ML models, agent, and UI:**
```bash
bash start_demo.sh
```

**To run the agent only:**
```bash
python run_demo_agent.py --step all --config configs/demo_agent.yaml
```

**To run with a random event:**
```bash
python run_demo_agent.py --step all --config configs/demo_agent.yaml --random
```

**To run with an option menu for RTUs and Fault Events:**
```bash
python run_demo_agent.py --step all --config configs/demo_agent.yaml --dynamic
```

**Fleet coverage:**
The agent runs across all available rtus and events.

**Where to find the results:**
Reports are saved to `S3_Staging/Demo_output/` as `_diagnostic_report.txt` and `_evaluation.txt`.
Memory is saved to `HVAC_Diagnostic_Agent/outputs/memory/`.

### 6. Run the BMS Fault Detection Display

A dedicated display file (`display_bms.py`) was created for the BMS fault detection pipeline.

**To run the display separately:**
```bash
streamlit run display_bms.py
```

**Note:** The one-click `bash start_demo.sh` already launches this automatically after the agent finishes.

### 7. Run the dynamic UI display

**To run the automated display:** First run the whole pipeline and be careful with configs.
`streamlit run display.py -- --mode bms`

---

## 🎛 The Configuration System

A single `.yaml` configuration file acts as the "Instruction Manual" for a specific pipeline run. It tells the orchestrator exactly what data to download and what parameters to use for the Python scripts.
  
---