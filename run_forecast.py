import argparse
import subprocess
import sys
import os
from pathlib import Path

# =============================================================================
# run_forecast.py
# Orchestrator for the Chronos-2 forecast pipeline.
# Calls the steps sequentially using the same config yaml.
#
# Usage:
#   python run_forecast.py --config configs/run_forecast.yaml
#   python run_forecast.py --step forecast --config configs/run_forecast.yaml
#   python run_forecast.py --step features --config configs/run_forecast.yaml
#   python run_forecast.py --step classify --config configs/run_forecast.yaml
#   python run_forecast.py --step agent   --config configs/run_forecast.yaml
#
# Steps:
#   forecast  -> chronos2-forecast.py        (Chronos-2 inference, batch all RTUs)
#   features  -> generic_staging_model_v2.py (feature engineering, forecast mode)
#   classify  -> version2.py                 (CatBoost fault classification)
#   agent     -> HVAC_Diagnostic_Agent/app/demo_agent.py  (AI diagnostic agent)
#   all       -> runs all four in order (default)
#
# NOTE: The config yaml must contain data_type: forecast so that the agent
# writes output files named *_forecast_diagnostic_report.txt, which is what
# the Streamlit UI reads when launched with --mode forecast.
# =============================================================================

SCRIPT_DIR = Path(__file__).parent


def run_step(label, script_path, config_path):
    """Runs a pipeline step as a subprocess and exits on failure."""
    print(f"\n{'='*60}")
    print(f"STEP: {label}")
    print(f"Script: {script_path}")
    print(f"Config: {config_path}")
    print(f"{'='*60}\n")

    result = subprocess.run(
        [sys.executable, str(script_path), "--config", config_path],
        check=False,
    )

    if result.returncode != 0:
        print(f"\n[ERROR] Step '{label}' failed with return code {result.returncode}.")
        print("Stopping pipeline.")
        sys.exit(result.returncode)

    print(f"\n[OK] Step '{label}' completed successfully.")


def main():
    parser = argparse.ArgumentParser(description="Forecast pipeline orchestrator")
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        choices=["forecast", "features", "classify", "agent", "all"],
        help="Pipeline step to run (default: all)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/run_forecast.yaml",
        help="Path to the forecast config yaml"
    )
    args = parser.parse_args()

    config_path = args.config

    # Resolve script paths relative to this file's location
    forecast_script = SCRIPT_DIR / "Forecasting" / "chronos2-forecast.py"
    features_script = SCRIPT_DIR / "Forecasting" / "generic_staging_model_v2.py"
    classify_script = SCRIPT_DIR / "Forecasting" / "version2.py"
    agent_script    = SCRIPT_DIR / "HVAC_Diagnostic_Agent" / "app" / "demo_agent.py"

    # Verify scripts exist before starting
    for script in [forecast_script, features_script, classify_script, agent_script]:
        if not script.exists():
            print(f"[ERROR] Script not found: {script}")
            sys.exit(1)

    if args.step == "forecast":
        run_step("Chronos-2 Forecast", forecast_script, config_path)

    elif args.step == "features":
        run_step("Feature Engineering (forecast mode)", features_script, config_path)

    elif args.step == "classify":
        run_step("CatBoost Fault Classification", classify_script, config_path)

    elif args.step == "agent":
        run_step("AI Diagnostic Agent (forecast)", agent_script, config_path)

    elif args.step == "all":
        run_step("Chronos-2 Forecast", forecast_script, config_path)
        run_step("Feature Engineering (forecast mode)", features_script, config_path)
        run_step("CatBoost Fault Classification", classify_script, config_path)
        run_step("AI Diagnostic Agent (forecast)", agent_script, config_path)

    print(f"\n{'='*60}")
    print("Pipeline finished.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
