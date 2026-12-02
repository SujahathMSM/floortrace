import json
import time

import cv2
import numpy as np
import supervision as sv

from demo import letterbox
from floor_tracking import map_position, pedestrian_detections
from yolox import YoloX


# Keep weaker detections available to help match existing tracks.
model = YoloX("/workspace/models/yolox.onnx", confThreshold=0.10)
tracker = sv.ByteTrack(frame_rate=10)

stream = cv2.VideoCapture(
    "rtsp://mediamtx:8554/camera",
    cv2.CAP_FFMPEG,
    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000],
)
from PIL import Image

grid = np.full((401, 401, 3), 255, dtype=np.uint8)
for p in range(0, 401, 100):
    cv2.line(grid, (p, 0), (p, 400), (210, 210, 210), 1)
    cv2.line(grid, (0, p), (400, p), (210, 210, 210), 1)

map_frames = []

try:
    if not stream.isOpened():
        raise SystemExit("Could not connect to the camera stream.")

    for number in range(1, 21):
        ok, frame = stream.read()
        if not ok:
            raise SystemExit(f"Could not read frame {number}.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        model_input, scale = letterbox(rgb)
        people = pedestrian_detections(model.infer(model_input), scale)

        # Update once per frame, even when YOLOX sees zero people.
        tracked = tracker.update_with_detections(people)

        preview = frame.copy()

        # Draw every person box that YOLOX passed to ByteTrack.
        for box in people.xyxy:
            left, top, right, bottom = box.round().astype(int)
            cv2.rectangle(preview, (left, top), (right, bottom), (0, 255, 255), 1)

        for track_id, box in zip(tracked.tracker_id, tracked.xyxy):
            left, top, right, bottom = box.round().astype(int)
            foot = ((left + right) // 2, bottom)

            cv2.rectangle(preview, (left, top), (right, bottom), (0, 220, 0), 2)
            cv2.circle(preview, foot, 4, (0, 0, 255), -1)

            label_position = (max(0, left), max(18, top - 5))
            cv2.putText(preview, f"#{track_id}", label_position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(preview, f"#{track_id}", label_position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        filename = f"/workspace/track-preview/frame-{number:02d}.jpg"
        if not cv2.imwrite(filename, preview):
            raise SystemExit(f"Could not save {filename}")

        overhead = grid.copy()
        map_tracks = []
        labels = []

        for track_id, box in zip(tracked.tracker_id, tracked.xyxy):
            left, top, right, bottom = box
            foot_x = round((left + right) / 2)
            foot_y = round(bottom)
            labels.append(f"#{track_id} at ({foot_x}, {foot_y})")

            # Only the pavement inside our four chosen corners is on this map.
            position = map_position(foot_x, foot_y)
            if position is None:
                continue

            x, z = position
            map_tracks.append({
                "id": int(track_id),
                "cls": "person",
                "x": round(float(x), 2),
                "z": round(float(z), 2),
            })
            px, py = round(x * 4), round(z * 4)

            cv2.circle(overhead, (px, py), 6, (0, 0, 255), -1)
            label_at = (min(px + 8, 360), max(py - 6, 18))
            cv2.putText(overhead, f"#{track_id}", label_at,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1,
                        cv2.LINE_AA)

        print(f"Frame {number:02d}: {', '.join(labels) or 'no tracked people'}",
              flush=True)
        print(json.dumps({"ts": time.time(), "tracks": map_tracks}), flush=True)
        map_frames.append(Image.fromarray(cv2.cvtColor(overhead, cv2.COLOR_BGR2RGB)))

    map_frames[0].save(
        "/workspace/overhead-tracks.gif",
        save_all=True,
        append_images=map_frames[1:],
        duration=100,  # 100 ms per frame matches the 10 fps camera
        loop=0,
    )
finally:
    stream.release()
