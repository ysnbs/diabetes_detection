# ---- builder: install dependencies into a virtualenv ----
FROM python:3.11-slim AS builder
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip setuptools wheel   # bundled old copies have CVEs (Trivy)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt pyyaml \
    && pip uninstall -y pip   # pip is not needed at runtime (and its vendored setuptools copy has a CVE)

# ---- runtime: only the venv, code and model ----
FROM python:3.11-slim AS runtime
# Debian security updates + system setuptools/wheel upgrade: fixes the CVEs Trivy finds in the base image
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --upgrade setuptools wheel \
    && useradd --create-home --uid 1000 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY --chown=appuser src/__init__.py src/preprocess.py src/
COPY --chown=appuser api/ api/
COPY --chown=appuser models/model.joblib models/imputer.json models/selected_features.json models/
RUN mkdir -p logs && chown appuser logs
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
