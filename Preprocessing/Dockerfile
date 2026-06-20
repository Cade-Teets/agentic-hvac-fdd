# ---------------------------------------------------------
# 1. The Foundation
# ---------------------------------------------------------
# WHY: We use '-slim' instead of the standard Python image to strip out 
# unnecessary OS bloat. This drops the image size from ~1GB to ~150MB, 
# making your container builds much faster and significantly reducing 
# cloud computing costs when eventually deploying to AWS.
FROM python:3.10-slim

# ---------------------------------------------------------
# 2. System Settings
# ---------------------------------------------------------
# WHY: Prevents Python from cluttering our container with hidden compiled 
# '.pyc' files. We want this container to be completely stateless and clean.
ENV PYTHONDONTWRITEBYTECODE=1

# WHY: Forces Python to blast all print() statements and crash errors 
# directly to your VS Code terminal instantly. Without this, errors can 
# get trapped in a hidden buffer, making debugging difficult.
ENV PYTHONUNBUFFERED=1

# ---------------------------------------------------------
# 3. The Workspace
# ---------------------------------------------------------
# WHY: We don't want to dump our code into the root directory of the Linux 
# container. This creates a dedicated, organized folder for our pipeline.
WORKDIR /app

# ---------------------------------------------------------
# 4. The Bill of Materials
# ---------------------------------------------------------
# WHY: We copy ONLY the requirements file first, rather than the whole 
# project. The container engine caches steps; if you only change your Python 
# code later, it won't waste time reinstalling these libraries.
COPY Preprocessing/requirements.txt .

# ---------------------------------------------------------
# 5. The Installation
# ---------------------------------------------------------
# WHY: The '--no-cache-dir' flag is crucial. It tells pip to delete the 
# temporary downloaded installation files immediately after installing. 
# This keeps our final container image as physically small as possible.
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------
# 6. Copy the Application Code
# ---------------------------------------------------------
# WHY: Now that the heavy dependencies are installed and cached, 
# we bring in the actual Python scripts and configurations.
# Assuming you are building from the repository root:
COPY Preprocessing/src/ /app/src/

# ---------------------------------------------------------
# 7. The Execution Command
# ---------------------------------------------------------
# WHY: This is the default action the container will take when 
# the Orchestrator wakes it up.
# Blank for right now, as the Orchestrator will specify the exact command to run.