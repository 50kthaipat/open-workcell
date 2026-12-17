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

COPY requirements.txt ./
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.txt

COPY --chown=appuser:appuser src ./src

USER appuser

EXPOSE 8000

CMD ["uvicorn", "open_workcell.ui.app:app", "--host", "0.0.0.0", "--port", "8000"]
