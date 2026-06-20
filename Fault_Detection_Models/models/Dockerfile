FROM python:3.10-slim

# Standardize working directory to match the LLM container
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt scipy==1.11.4

# Copy everything into /app
COPY . .

ENV PYTHONUNBUFFERED=1

CMD ["bash"]