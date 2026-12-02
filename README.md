# FloorTrace

Follow a pedestrian from a fixed camera onto a live overhead map. FloorTrace tracks people with YOLOX and ByteTrack, projects their foot positions onto the ground plane, and sends the camera image and map coordinates to the browser together. A box labeled `#7` and a dot labeled `#7` come from the same frame.

![FloorTrace running on the demo clip. Numbered boxes follow pedestrians on the left while matching dots move across the overhead map on the right.](docs/assets/live-tracking.gif)

The dashed outline marks the mapped pavement. A pedestrian appears on the map while the bottom centre of their tracked box lies inside that outline. IDs belong to tracks and can change after a prolonged occlusion or a camera reconnect.

## Run the demo

You need Git and Docker with Compose. The repository includes the demo clip and the YOLOX ONNX model. The first build downloads container images and Python dependencies. Detection runs on the CPU.

```sh
git clone https://github.com/SujahathMSM/floortrace.git
cd floortrace
docker compose up --build -d
```

**[Open the live viewer on localhost](http://127.0.0.1:8765/)**. When the status reads **Camera live**, follow one ID between the panels. The viewer can be live with zero dots when nobody is inside the mapped area.

| To… | Run |
| --- | --- |
| Check all three services | `docker compose ps` |
| Inspect startup or camera connection problems | `docker compose logs --tail=50 demo-camera mediamtx processor` |
| Stop the demo | `docker compose down` |

## How a frame reaches the browser

```mermaid
flowchart LR
    clip["Demo clip"] --> ff["FFmpeg<br/>Loop at source speed"]
    ff -->|H.264 over RTSP| mtx["MediaMTX<br/>/camera"]
    mtx --> cap["OpenCV<br/>Latest camera frame"]
    cap --> det["YOLOX + ByteTrack<br/>Person boxes and IDs"]
    det --> map["Homography<br/>Foot point to floor position"]
    map --> api["FastAPI<br/>Latest snapshot"]
    api -->|WebSocket| web["Browser<br/>Camera and overhead map"]
```

- **Ingest.** The `demo-camera` container publishes a looping clip to MediaMTX. The processor reads `rtsp://mediamtx:8554/camera` on the Compose network. A host-side RTSP player can use `rtsp://127.0.0.1:8554/camera` with TCP transport.
- **Tracking.** One worker runs inference for all viewers. It takes the newest captured frame, filters detections to the person class, and passes boxes and confidence scores to ByteTrack. If the camera drops, the reader reconnects and tracking restarts for the new session.
- **Display.** The processor encodes the same frame as a JPEG and attaches its mapped boxes and positions. The browser decodes the image, draws both panels, and acknowledges the update. This keeps the camera and map paired even when inference slows down.

## From image pixels to floor coordinates

![A tracked pedestrian and four labeled pavement landmarks in camera pixels, beside the corresponding point on a square overhead grid.](docs/assets/ground-plane.jpg)

For a box with edges `left`, `right`, and `bottom`, FloorTrace uses `((left + right) / 2, bottom)` as the foot point. Four corresponding points define a homography. OpenCV computes the transform once and applies it to each foot point inside the pavement boundary.

| Point | Camera pixel (u, v) | Demo map (x, z) |
| --- | --- | --- |
| A | (258, 213) | (0, 0) |
| C | (702, 238) | (100, 0) |
| B | (684, 452) | (100, 100) |
| D | (170, 258) | (0, 100) |

The demo uses **relative units from 0 to 100 on each axis**, with the origin at the upper left. For example, pixel `(309, 292)` maps to approximately `(57.47, 88.47)`. To report metres, supply surveyed floor coordinates for the four landmarks. A new camera position or crop requires new pixel correspondences. [Calibration and pedestrian filtering](processor/yolox_demo/floor_tracking.py)

<details>
<summary>See just the tracked foot points in motion</summary>

![A short map-only replay. Each labeled red dot follows one tracked foot point through the calibrated region.](overhead-tracks.gif)

This earlier 20-frame replay shows the mapping on its own. The live service continues reading frames while the demo is running.

</details>

## WebSocket interface

| Endpoint | Snapshot contents |
| --- | --- |
| `/ws` | Status, timestamp, and the current list of mapped tracks |
| `/ws?camera=1` | The same snapshot, plus the JPEG, labeled boxes, foot points, and calibration polygon on live updates |

Example map-only message:

```json
{"status":"live","ts":1806552000.12,"tracks":[{"id":7,"cls":"person","x":57.47,"z":88.47}]}
```

`ts` is Unix time in seconds recorded when the processor reads the frame. Each snapshot replaces the previous list. An empty `tracks` array clears the map. The other status values are `connecting` and `processing_error`.

```mermaid
sequenceDiagram
    participant P as Processor
    participant S as WebSocket server
    participant B as Browser
    P->>S: Update latest snapshot
    S->>B: Send snapshot
    P->>S: New frames replace the latest snapshot
    B->>S: ack
    S->>B: Send newest available snapshot
```

Custom clients must reply with the text `ack` after each message, including repeated snapshots. Each viewer has at most one unacknowledged update. The server gives a send and its acknowledgement three seconds in total, then disconnects a stalled viewer. Other viewers continue independently. [Server implementation](processor/yolox_demo/live_map.py) · [Browser implementation](processor/yolox_demo/viewer.html)

## Use a different camera

Set `FLOORTRACE_RTSP` under `processor.environment` in the Compose file to an RTSP URL reachable **from the container**. Update the four calibration pairs for that view and run `docker compose up --build -d` again. The example FFmpeg publisher can keep running independently while the processor reads the new source. [Compose configuration](compose.yaml)

## Further reading and credits

- The illustrated project walkthrough compares the original HOG pedestrian detector with YOLOX on the same scene. [Walkthrough](docs/v1_v2/README.md) · [PDF](docs/v1_v2/FloorTrace-v1-v2.pdf)
- The footage is OpenCV's `vtest.avi` sample. [Original clip](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)
- Inference uses the OpenCV Zoo YOLOX example and ONNX weights. [Detector example](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) · [Model file](https://huggingface.co/opencv/object_detection_yolox/blob/main/object_detection_yolox_2022nov.onnx)
- Tracking uses Supervision's ByteTrack implementation. [ByteTrack implementation](https://github.com/roboflow/supervision/blob/0.22.0/supervision/tracker/byte_tracker/core.py)
