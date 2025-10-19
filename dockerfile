FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# faiss needs libgomp on some distros
RUN apt-get update && apt-get install -y git libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# NOTE: No model warm-up here. Models download on first run inside the container.

COPY app ./app
RUN mkdir -p data/index && touch data/index/.keep

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
