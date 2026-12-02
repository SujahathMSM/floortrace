FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir opencv-python-headless==4.12.0.88
RUN pip install --no-cache-dir supervision==0.22.0
RUN pip install --no-cache-dir fastapi==0.133.1 uvicorn==0.41.0 websockets==15.0.1
COPY yolox_demo/*.py yolox_demo/viewer.html /app/
