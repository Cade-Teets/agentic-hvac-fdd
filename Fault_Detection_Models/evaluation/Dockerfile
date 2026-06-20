# /Fault_Detection_Models/evaluation/Dockerfile
FROM python:3.10-slim

WORKDIR /workspace

# Install your specific ML requirements and Jupyter
COPY requirements_dev.txt .
RUN pip install --no-cache-dir -r requirements_dev.txt jupyterlab

# Install the Colab WebSocket extension
RUN pip install jupyter_http_over_ws
RUN jupyter server extension enable --py jupyter_http_over_ws

# Expose the standard Jupyter port
EXPOSE 8888

# Boot the Jupyter server, disable the token for easy local access, and bind to all IPs
CMD jupyter lab --ip=127.0.0.1 --port=8888 --no-browser --allow-root --ServerApp.disable_checkpoints=True --NotebookApp.token="${JUPYTER_TOKEN}"