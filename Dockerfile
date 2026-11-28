# One container serves both the FastAPI API (/api) and the Flutter web app (/).

# ---- 1. Build the Flutter web app -------------------------------------------------------
FROM ghcr.io/cirruslabs/flutter:3.32.0 AS web
WORKDIR /src
COPY frontend/pubspec.yaml frontend/analysis_options.yaml ./
RUN flutter pub get
COPY frontend/ ./
RUN flutter build web --release

# ---- 2. Python API server ---------------------------------------------------------------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install -r requirements.txt
COPY backend/app ./app
COPY --from=web /src/build/web ./static
ENV STATIC_DIR=/app/static
# Small hosting plans get a fraction of one CPU: one thread per library avoids heavy slowdowns.
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EXPOSE 8000
# One worker: the background scheduler lives inside the web process.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
