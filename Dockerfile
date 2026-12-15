# CareerPilot Backend Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, ingestion scripts, data, and benchmark summary
COPY careerpilot/ ./careerpilot/
COPY knowledge-base/*.py ./knowledge-base/
COPY knowledge-base/data/ ./knowledge-base/data/
COPY eval/results.json ./eval/results.json
COPY api.py ./

# Environment defaults (override HF_HUB_OFFLINE=1 only when mounting pre-cached weights)
ENV HOST=0.0.0.0
ENV PORT=8000
ENV ENVIRONMENT=production
ENV HF_HOME=/root/.cache/huggingface
ENV HF_HUB_OFFLINE=0
ENV TRANSFORMERS_OFFLINE=0

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "careerpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
