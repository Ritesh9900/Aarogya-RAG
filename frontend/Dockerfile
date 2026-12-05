# syntax=docker/dockerfile:1

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app"

WORKDIR /app

RUN groupadd --gid 10001 aarogya \
    && useradd --uid 10001 --gid aarogya --shell /bin/bash --create-home aarogya

COPY frontend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY frontend ./frontend
RUN chown -R aarogya:aarogya /app

USER aarogya
WORKDIR /app/frontend

EXPOSE 8500

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8500', timeout=3)"]

CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8500", "--headless"]
