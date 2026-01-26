FROM python:3.11-slim

WORKDIR /app

# Install deps
COPY requirements-train.txt /app/requirements-train.txt
RUN pip install --no-cache-dir -r /app/requirements-train.txt

# Copy code + data
COPY datafiles /app/datafiles
COPY training /app/training

# Default command: run training
CMD ["python", "-m", "training.train"]
