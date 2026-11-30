# syntax=docker/dockerfile:1
#
# Runtime image: dependencies, then the package, then an unprivileged user.
# No dev tooling, no tests, no git metadata — the image is the deployable unit.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Dependencies first: this layer only rebuilds when requirements.txt changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as a non-root user; /srv stays owned by root so the code is read-only.
RUN useradd --system --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# Liveness only: /readyz is deliberately not used here, otherwise a Redis blip
# would make the orchestrator kill a perfectly healthy process.
HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]

# Requests are logged by the app's own middleware (with correlation IDs), so the
# duplicated uvicorn access log is switched off.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--no-access-log", "--proxy-headers", "--forwarded-allow-ips", "*"]
