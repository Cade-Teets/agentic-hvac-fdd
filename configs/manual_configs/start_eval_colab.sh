#!/bin/bash
# start_eval_colab.sh

echo "Building the interactive Jupyter container for evaluation..."
docker build -t fdd-interactive-eval ./Fault_Detection_Models/evaluation

echo "Starting Jupyter Server on port 8888..."
# Run the container in the background (-d), expose the port, and mount the specific directories
docker run -d --rm --name jupyter-eval-server \
  -p 8888:8888 \
  -v ${HOST_WORKSPACE_PATH}/Fault_Detection_Models/evaluation:/workspace/evaluation \
  -v ${HOST_WORKSPACE_PATH}/Fault_Detection_Models/models:/workspace/models \
  -v ${HOST_WORKSPACE_PATH}/configs:/workspace/configs \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/data/processed/:/workspace/S3_Staging/data/processed/ \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/trained_weights:/workspace/S3_Staging/trained_weights \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging/trigger_events:/workspace/S3_Staging/trigger_events \
  fdd-interactive-eval \
  jupyter notebook \
    --NotebookApp.allow_origin='https://colab.research.google.com' \
    --port=8888 \
    --NotebookApp.port_retries=0 \
    --ip=0.0.0.0 \
    --no-browser \
    --allow-root

echo "Server is running! Fetching the connection token..."
sleep 3 # Give the server a moment to start
docker logs jupyter-eval-server