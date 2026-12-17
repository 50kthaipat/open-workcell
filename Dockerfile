FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libosmesa6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home appuser

ENV MUJOCO_GL=osmesa
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

COPY requirements.lock ./
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.lock

COPY --chown=appuser:appuser src ./src

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import open_workcell; print(open_workcell.__version__)"]

ENTRYPOINT ["python", "-m", "open_workcell.cli.main"]
CMD ["doctor", "--json"]
