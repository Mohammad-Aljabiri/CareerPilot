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

# Copy source code and application assets
COPY careerpilot/ ./careerpilot/
COPY knowledge-base/data/ ./knowledge-base/data/
COPY api.py ./

# Environment defaults
ENV HOST=0.0.0.0
ENV PORT=8000
ENV ENVIRONMENT=production
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI application
CMD ["uvicorn", "careerpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
