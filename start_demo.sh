#!/bin/bash

# HVAC Fault Diagnostic Agent - Demo Launcher
# Runs the full end-to-end pipeline in one command
# Step 1: CatBoost ML model detects cooling faults from BMS data
# Step 2: Claude AI agent investigates each fault, queries event history,
#         validates output, and generates a structured diagnostic report
# Step 3: Streamlit UI displays the reports for field technicians

echo "Running ML Fault Detection and AI Diagnostic Agent..."
python run_pipeline.py --step all --config configs/demo_agent.yaml --random

echo "Backend complete. Launching Fault Diagnostic UI..."
streamlit run display_bms.py