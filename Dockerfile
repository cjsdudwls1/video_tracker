# CPU-only image for the web editor (analysis + export run on the server CPU).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p models && curl -sSL -o models/yolo11s-pose.pt \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt

COPY vt vt
COPY configs configs
COPY webapp webapp
COPY analyze.py render.py effects.py ./

ENV VT_DATA=/data YOLO_CONFIG_DIR=/tmp/ultralytics PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "webapp.server:app", "--host", "0.0.0.0", "--port", "8000"]
