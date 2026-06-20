import os
import sys
import yaml
import boto3
import argparse
import subprocess
import shutil
from botocore.exceptions import ClientError
from pathlib import Path
import docker
from docker.errors import ImageNotFound, BuildError

# Checks .env file for S3 bucket URI, otherwise uses generic URI
S3_BUCKET_URI = os.environ.get("S3_BUCKET_URI", "s3://your-custom-bucket-name/S3_Staging")

def verify_and_login(force_login=False):
    """
    Handles AWS authentication.
    If force_login=True, it bypasses the check and explicitly triggers a new session.
    """
    if force_login:
        print("🔄 Explicit login requested. Triggering new AWS session...")
        _trigger_login()
        return

    print("🔄 Verifying existing AWS session...")
    try:
        sts_client = boto3.client('sts')
        identity = sts_client.get_caller_identity()
        print(f"✅ AWS Connection Valid (Account: {identity['Account']}).")
        return True
    except ClientError:
        print("⚠️ AWS session expired or not found.")
        _trigger_login()

def _trigger_login():
    """Executes the modern CLI v2 login flow."""
    print("🚀 Triggering 'aws login --remote'...")
    result = subprocess.run(["aws", "login", "--remote"])
    
    if result.returncode == 0:
        print("\n✅ Login successful! Environment is authenticated for 12 hours.")
        return True
    else:
        print("\n❌ Login failed or was canceled. Exiting.")
        sys.exit(1)

def sync_from_s3(config_path):
    """
    ONE-WAY PULL: Strictly mirrors the cloud to the local machine.
    Supports full bucket mirroring or surgical pulls based on the config.
    """
    print(f"🔍 Reading data requirements from {config_path}...")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    data_reqs = config.get("data_requirements", {})
    specify_paths = data_reqs.get("specify", False)
    
    if not specify_paths:
        print(f"🌍 'specify: False' detected. Mirroring the ENTIRE S3 bucket...")
        subprocess.run(["aws", "s3", "sync", S3_BUCKET_URI, "S3_Staging/", "--exact-timestamps", "--delete"])
        print("✅ Full sync complete.")
        return

    print("🎯 'specify: True' detected. Mirroring only requested paths...")
    required_paths = data_reqs.get("paths", [])
    
    if not required_paths:
        print("⚠️ 'specify: True' was set, but no 'paths' were provided in config. Skipping sync.")
        return

    for path in required_paths:
        s3_source = f"{S3_BUCKET_URI}/{path}"
        local_target = f"S3_Staging/{path}"
        is_file = os.path.splitext(path)[1] != ""
        
        if is_file:
            print(f"📄 Downloading file: {path}...")
            subprocess.run(["aws", "s3", "cp", s3_source, local_target])
        else:
            print(f"📁 Mirroring folder: {path}...")
            subprocess.run(["aws", "s3", "sync", s3_source, local_target, "--exact-timestamps", "--delete"])
            
    print("✅ Specific sync complete.")


def check_and_build_image(image_name, build_context_path):
    """Checks if an image exists via the Docker API, and builds it if it doesn't."""
    # Automatically connect to the local Docker daemon
    client = docker.from_env()
    
    try:
        # Attempt to find the image locally
        client.images.get(image_name)
        print(f"✅ Image '{image_name}' found locally. Skipping build.")
        
    except ImageNotFound:
        print(f"🛠️ Image '{image_name}' not found. Building from {build_context_path}...")
        try:
            # Build the image using the API
            # rm=True cleans up intermediate containers automatically
            client.images.build(path=build_context_path, tag=image_name, rm=True)
            print(f"✅ Successfully built '{image_name}'.")
            
        except BuildError as e:
            print(f"❌ Build failed!")
            # The SDK provides a neat build log generator we can iterate through
            for chunk in e.build_log:
                if 'stream' in chunk:
                    print(chunk['stream'].strip())
            raise e


def run_container(image_name, script_path, config_path, build_context):
    """Generic container runner for pipeline steps."""

    # Guarantee the image exists before proceeding
    check_and_build_image(image_name, build_context)

    # Ensure DooD mounts use the host's actual file path
    host_workspace = os.environ.get("HOST_WORKSPACE_PATH", os.getcwd())
    aws_profile = os.environ.get("AWS_PROFILE", "default")

    subprocess.run([
        "docker", "run", "--rm", "-it",  
        "-e", f"AWS_PROFILE={aws_profile}",
        # Boto3 will automatically read these inside the container
        "-e", f"AWS_ACCESS_KEY_ID={os.environ.get('AWS_ACCESS_KEY_ID', '')}",
        "-e", f"AWS_SECRET_ACCESS_KEY={os.environ.get('AWS_SECRET_ACCESS_KEY', '')}",
        "-e", f"AWS_SESSION_TOKEN={os.environ.get('AWS_SESSION_TOKEN', '')}",
        "-e", f"AWS_DEFAULT_REGION={os.environ.get('AWS_DEFAULT_REGION', 'us-east-1')}",
        # Mount the workspace, but NO credential folders
        "-v", f"{host_workspace}:/app",
        image_name,
        "python", script_path,
        "--config", config_path
    ])

def main():
    parser = argparse.ArgumentParser(description="Agentic Capstone Pipeline Orchestrator")
    parser.add_argument("--step", choices=["login", "verify_aws_session", "sync", "preprocess", "models", "agent", "all",], required=True)
    parser.add_argument("--config", required=False, help="Path to config.yaml")
    parser.add_argument("--random", action="store_true", help="Pick a random RTU file and event")
    parser.add_argument("--dynamic", action="store_true", help="Choose own RTU file and event interactively")
    args = parser.parse_args()

    trigger_dir     = Path("S3_Staging/trigger_events")
    demo_output_dir = Path("S3_Staging/Demo_output")
    
    if args.step == "verify_aws_session":
        verify_and_login(force_login=False)
        sys.exit(0)

    if args.step == "login":
        verify_and_login(force_login=True)
        sys.exit(0)
        
    if not args.config and args.step in ["sync", "preprocess", "agent", "all"]:
        parser.error(f"--config is required to run the '{args.step}' step.")

    if args.step in ["sync"]:
        sync_from_s3(args.config)

    # Wipes old trigger events first to prevent stale data from carrying over.
    if args.step in ["models", "all"]:
        print("Wiping old trigger events to prevent data contamination...")
        if trigger_dir.exists():
            shutil.rmtree(trigger_dir)
        trigger_dir.mkdir(parents=True, exist_ok=True)

        run_container(
            "model-inference-engine",
            "Fault_Detection_Models/models/generic_staging/version1.py",
            args.config,
            "Fault_Detection_Models/models"
        )
    
    # Run the AI diagnostic agent.
    # Reads the fault event JSON files produced by the ML models,
    # calls Claude via Bedrock with tool use, validates the output,
    # and saves the diagnostic report to Demo_output/.
    if args.step in ["llm", "all"]:
        if not list(trigger_dir.glob("*_summary.json")):
            print("No fault summaries found. Skipping agent generation.")
        else:
            print("Wiping old Demo reports for a clean run...")
            if demo_output_dir.exists():
                shutil.rmtree(demo_output_dir)
            demo_output_dir.mkdir(parents=True, exist_ok=True)

            print("Generating AI Diagnostic natively...")

            # Build the command — add --random flag if requested
            cmd = [
                "python",
                "HVAC_Diagnostic_Agent/app/demo_agent.py",
                "--config", args.config
            ]
            if args.random:
                cmd.append("--random")
            if args.dynamic:
                cmd.append("--dynamic")

            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"LLM generation failed: {e}")
        run_container(
            "llm-inference-engine", 
            "HVAC_Diagnostic_LLM/app/main.py", 
            args.config,
            "HVAC_Diagnostic_LLM"     
        )
        
    

if __name__ == "__main__":
    main()