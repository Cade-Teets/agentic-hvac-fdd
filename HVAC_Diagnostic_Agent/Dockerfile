# Use a lightweight official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory to match your bash script mounts
WORKDIR /app

# Prevent Python from writing pyc files to disc and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Ensure the app directory is recognized as a module path
ENV PYTHONPATH=/app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the relevant project directories into the container
COPY app/ ./app/
COPY context/ ./context/

# Create the outputs directory so the container has a place to write files
RUN mkdir -p ./outputs

# Set the default command to run your main application
CMD ["python", "app/demo_agent.py"]