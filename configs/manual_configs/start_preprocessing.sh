#!/bin/bash
set -e

echo "Building the Inference & Statistics container..."
docker build -f Preprocessing/Dockerfile -t data-prep-image .

echo "Starting Data Preprocessing container..."
docker run -it --rm \
  -v ${HOST_WORKSPACE_PATH}/S3_Staging:/app/S3_Staging \
  -v ${HOST_WORKSPACE_PATH}/configs:/app/configs \
  -v ${HOST_WORKSPACE_PATH}/Preprocessing/src:/app/src \
  data-prep-image bash