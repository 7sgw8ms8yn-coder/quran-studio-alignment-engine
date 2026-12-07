FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install \
    --no-cache-dir \
    -r requirements.txt

# Bake the speech model into the image so a sleeping container doesn't
# re-download it from Hugging Face every time it wakes up. The app reads the
# same WHISPER_MODEL_NAME, so the baked model is the one it loads.
ARG WHISPER_MODEL_NAME=OdyAsh/faster-whisper-base-ar-quran
ENV WHISPER_MODEL_NAME=${WHISPER_MODEL_NAME}
ENV HF_HOME=/opt/hf-cache
RUN python -c "import os; from faster_whisper import WhisperModel; WhisperModel(os.environ['WHISPER_MODEL_NAME'], device='cpu', compute_type='int8')"

COPY app ./app

RUN mkdir -p /tmp/quran-studio

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]