FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libosmesa6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home appuser \
    && mkdir -p /app/data && chown appuser:appuser /app/data

ENV MUJOCO_GL=osmesa
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

COPY requirements.txt ./
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.txt

COPY src ./src

EXPOSE 8000 5020 4840

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

ENTRYPOINT ["python", "-m", "open_workcell.cli.main"]
CMD ["sim", "--host", "0.0.0.0", "--http-port", "8000", "--modbus-port", "5020", "--opcua-port", "4840", "--db-path", "/app/data/workcell_edge.db"]
