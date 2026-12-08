# Prediction service image. Not built or tested: Docker was not available where this was written.
# Build the model first (python -m rul.export), then: docker build -t engine-rul . && docker run -p 8000:8000 engine-rul
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY rul/ rul/
COPY models/ models/

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "rul.api:app", "--host", "0.0.0.0", "--port", "8000"]
