import asyncio
import base64
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Condition, Event, Thread

import cv2
import supervision as sv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from demo import letterbox
from floor_tracking import camera, map_position, pedestrian_detections
from yolox import YoloX


log = logging.getLogger("uvicorn.error")
folder = Path(__file__).resolve().parent


class LiveMap:
    def __init__(self, url, model_path):
        self.url = url
        self.model = YoloX(model_path, confThreshold=0.10)
        self.condition = Condition()
        self.stop = Event()
        self.frame = None
        self.session = 0
        self.frame_number = 0
        self.latest = {"status": "connecting", "ts": time.time(), "tracks": []}
        self.threads = [
            Thread(target=self.capture, name="camera", daemon=True),
            Thread(target=self.process, name="tracking", daemon=True),
        ]

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        for thread in self.threads:
            thread.join()

    def capture(self):
        while not self.stop.is_set():
            stream = cv2.VideoCapture()
            try:
                stream.open(self.url, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ])
                while stream.isOpened() and not self.stop.is_set():
                    ok, frame = stream.read()
                    if not ok:
                        break
                    with self.condition:
                        self.frame_number += 1
                        self.frame = (self.frame_number, self.session, time.time(), frame)
                        self.condition.notify()
            except cv2.error:
                log.exception("Camera read failed")
            finally:
                stream.release()
                with self.condition:
                    self.frame = None
                    self.session += 1
                    self.latest = {"status": "connecting", "ts": time.time(), "tracks": []}
            if not self.stop.wait(1):
                log.warning("Reconnecting to the camera")

    def process(self):
        previous_frame = 0
        previous_session = None
        while not self.stop.is_set():
            with self.condition:
                self.condition.wait_for(lambda: self.stop.is_set() or
                                        (self.frame and self.frame[0] != previous_frame))
                if self.stop.is_set():
                    return
                previous_frame, session, ts, frame = self.frame
            try:
                if previous_session != session:
                    tracker = sv.ByteTrack(frame_rate=10)
                    previous_session = session
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                model_input, scale = letterbox(rgb)
                people = pedestrian_detections(self.model.infer(model_input), scale)
                tracked = tracker.update_with_detections(people)
                tracks = []
                boxes = []
                for track_id, (left, top, right, bottom) in zip(tracked.tracker_id, tracked.xyxy):
                    foot = (round((left + right) / 2), round(bottom))
                    position = map_position(*foot)
                    if position is not None:
                        x, z = position
                        tracks.append({"id": int(track_id), "cls": "person",
                                       "x": round(float(x), 2), "z": round(float(z), 2)})
                        boxes.append({"id": int(track_id),
                                      "xyxy": [round(v) for v in (left, top, right, bottom)],
                                      "foot": foot})
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    raise ValueError("Could not encode camera frame")
                snapshot = {"status": "live", "ts": ts, "tracks": tracks, "camera": {
                    "jpeg": base64.b64encode(jpeg).decode("ascii"), "boxes": boxes,
                    "area": camera.tolist(),
                }}
            except Exception:
                log.exception("Frame processing failed")
                snapshot = {"status": "processing_error", "ts": ts, "tracks": []}
                previous_session = None
                self.stop.wait(1)
            with self.condition:
                if self.session == session:
                    self.latest = snapshot

    def snapshot(self):
        with self.condition:
            return self.latest


@asynccontextmanager
async def lifespan(app):
    url = os.getenv("FLOORTRACE_RTSP", "rtsp://127.0.0.1:8554/camera")
    model = os.getenv("FLOORTRACE_MODEL", str(folder.parent.parent / "models" / "yolox.onnx"))
    worker = LiveMap(url, model)
    app.state.worker = worker
    for thread in worker.threads:
        thread.start()
    try:
        yield
    finally:
        await asyncio.to_thread(worker.close)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/")
def viewer():
    return FileResponse(folder / "viewer.html", headers={"Cache-Control": "no-store"})


@app.websocket("/ws")
async def stream_map(socket: WebSocket):
    await socket.accept()
    include_camera = socket.query_params.get("camera") == "1"
    previous = None
    last_sent = 0.0
    try:
        while True:
            snapshot = app.state.worker.snapshot()
            now = time.monotonic()
            if snapshot is not previous or now - last_sent >= 1:
                # One outstanding snapshot per viewer. After its ACK, take the newest.
                async with asyncio.timeout(3):
                    payload = snapshot if include_camera else {
                        key: value for key, value in snapshot.items() if key != "camera"
                    }
                    await socket.send_json(payload)
                    if await socket.receive_text() != "ack":
                        await socket.close(code=1008)
                        return
                previous = snapshot
                last_sent = now
            await asyncio.sleep(0.1)
    except TimeoutError:
        try:
            await asyncio.wait_for(socket.close(code=1013), timeout=1)
        except (TimeoutError, WebSocketDisconnect, OSError):
            pass
    except (WebSocketDisconnect, OSError):
        pass
