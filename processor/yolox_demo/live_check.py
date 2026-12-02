from collections import Counter

import cv2
from demo import classes, letterbox
from yolox import YoloX

model = YoloX("/workspace/models/yolox.onnx", confThreshold=0.35)
stream = cv2.VideoCapture(
    "rtsp://mediamtx:8554/camera",
    cv2.CAP_FFMPEG,
    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000],
)

try:
    if not stream.isOpened():
        raise SystemExit("Could not connect to the camera stream.")

    for number in range(1, 6):
        ok, frame = stream.read()
        if not ok:
            raise SystemExit(f"Could not read frame {number}.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        model_input, _ = letterbox(rgb)
        detections = model.infer(model_input)

        counts = Counter(classes[int(row[-1])] for row in detections)
        summary = ", ".join(f"{name}={count}" for name, count in counts.items())
        print(f"Frame {number}/5: {summary or 'no detections'}", flush=True)
finally:
    stream.release()
