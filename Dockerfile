FROM python:3.12-slim

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src ./src

RUN mkdir -p /app/data /app/eval_reports

EXPOSE 8000

# Factory pattern: no app instance at import time.
CMD ["uvicorn", "recon_copilot.api.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
