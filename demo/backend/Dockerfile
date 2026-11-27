# Diabetes Risk Prediction API - Render (free Docker web service) or any container host.
#
# The build context must be demo/ so the image can copy backend/ and artifacts/ side by side:
#   local:   docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
#   Render:  Dockerfile Path = demo/backend/Dockerfile, Docker Build Context Directory = demo
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenMP runtime required by LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    ARTIFACTS_DIR=/home/user/app/artifacts \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user backend/requirements.txt ./requirements.txt
RUN pip install --user -r requirements.txt

COPY --chown=user artifacts/model.joblib artifacts/metrics.json artifacts/presets.json ./artifacts/
COPY --chown=user backend/app ./app

# Render injects $PORT at runtime; 7860 is the local default.
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'), timeout=4)"

# Shell form so $PORT is expanded; exec keeps uvicorn as PID 1 to receive signals.
# A single worker keeps memory at ~230 MB (free instances have 512 MB).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips '*'"]
