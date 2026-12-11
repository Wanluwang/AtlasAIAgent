FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

# Install runtime dependencies.
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy application and verification script.
COPY atlas/ ./atlas/
COPY verify_all.py .

# Persistent runtime data directory.
RUN mkdir -p /app/data
VOLUME ["/app/data"]

EXPOSE 8001

CMD ["uvicorn", "atlas.app.main:app", "--host", "0.0.0.0", "--port", "8001"]
