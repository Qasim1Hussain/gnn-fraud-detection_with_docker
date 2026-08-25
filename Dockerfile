FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements-base.txt requirements-cpu.txt ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-cpu.txt

COPY src ./src
RUN mkdir -p /app/dataset /app/generated_pipelines /app/artifacts /app/prediction

CMD ["python", "-m", "src.inference"]