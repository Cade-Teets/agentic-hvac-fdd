#!/bin/bash
# start_jupyter.sh

echo "Building the interactive Jupyter container..."
docker build -t fdd-interactive-trainer ./Fault_Detection_Models/training

echo "Starting Jupyter Server on port 8888..."
# Run the container in the background (-d), expose the port, and mount the specific directories
docker run -d --rm --name jupyter-server \
  -p 8888:8888 \
  -v ${HOST_WORKSPACE_PATH}/Fault_Detection_Models/training:/workspace/training \
  -v ${HOST_WORKSPACE_PATH}/configs:/workspace/configs \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/data/processed/completed:/workspace/S3_Staging/data/processed/completed \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/trained_weights:/workspace/S3_Staging/trained_weights \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/trigger_events:/workspace/S3_Staging/trigger_events \
  fdd-interactive-trainer

echo "Server is running! You can now connect to it."