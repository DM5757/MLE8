FROM python:3.11-slim

WORKDIR /app

COPY requirements-infer.txt /app/requirements-infer.txt
RUN pip install --no-cache-dir -r /app/requirements-infer.txt

COPY datafiles /app/datafiles
COPY inference /app/inference

CMD ["python", "-m", "inference.run_inference"]
