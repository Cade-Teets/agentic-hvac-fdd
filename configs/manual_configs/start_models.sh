#!/bin/bash
# start_models.sh

echo "Building the Inference & Statistics container..."
docker build -t model-inference-engine ./Fault_Detection_Models/models

echo "Starting models container with mounted volumes..."
docker run -it --rm \
  -e AWS_PROFILE="${AWS_PROFILE:-default}" \
  -e AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID}" \
  -e AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY}" \
  -e AWS_SESSION_TOKEN="${AWS_SESSION_TOKEN}" \
  -e AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}" \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging:/app/S3_Staging \
  -v ${HOST_WORKSPACE_PATH}/configs:/app/configs \
  -v ${HOST_WORKSPACE_PATH}/Fault_Detection_Models/models:/app \
  model-inference-engine bash