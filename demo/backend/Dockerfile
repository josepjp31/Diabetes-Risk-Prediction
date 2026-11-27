# Diabetes Risk Prediction API - Hugging Face Spaces (Docker SDK) / any container host.
#
# The build context must contain backend/ and artifacts/ side by side:
#   local:  docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
#   HF:     the sync workflow lays out the Space repo as  Dockerfile, README.md, backend/, artifacts/
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenMP runtime required by LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    ARTIFACTS_DIR=/home/user/app/artifacts \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

COPY --chown=user backend/requirements.txt ./requirements.txt
RUN pip install --user -r requirements.txt

COPY --chown=user artifacts/model.joblib artifacts/metrics.json artifacts/presets.json ./artifacts/
COPY --chown=user backend/app ./app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
