# FloorTrace | From camera feed to detections

FloorTrace will place people and vehicles on a 3D floor map. This walkthrough covers the part already working: a looping demo camera, a Python reader, and two ways to detect objects. V1 refers to the HOG pedestrian experiment and V2 to the YOLOX detector. Both use the same video source.

## How a video file became a camera feed

![Video path from vtest.avi through FFmpeg and MediaMTX to Python](assets/stream-flow.png)

In `compose.yaml`, the `demo-camera` service runs FFmpeg. The volume `./media:/media:ro` makes the Windows media folder readable inside the container. FFmpeg opens the clip with `-i /media/vtest.avi`, reads it at its recorded pace with `-re`, and starts it again at the end with `-stream_loop -1`.

```text
-an -c:v libx264 -f rtsp -rtsp_transport tcp
rtsp://mediamtx:8554/camera
```

`-an` skips audio. `libx264` encodes H.264 video. The destination tells FFmpeg to publish over RTSP using TCP. Within Compose, `mediamtx` identifies the server, `8554` is its port, and `/camera` names the stream. Python connects to the same address to read it.

### What you proved

MediaMTX reported the camera stream online. A separate FFmpeg reader decoded ten frames. Python then received a 768 × 576 frame from the same stream. Saving one frame as `frame.jpg` gave both detectors exactly the same scene to examine.

### Where the Python code runs

`processor/Dockerfile` starts with Python 3.11 and installs OpenCV and Supervision. Building it creates the processor image. Each `docker compose run --rm` test starts a temporary container from that image. Mounting the project at `/workspace` lets that container read your scripts and save results back to Windows.

<!-- page -->

## V1 | How detect_people.py finds pedestrians

`processor/detect_people.py` takes a saved frame or an RTSP stream. Its `mark_people(frame)` function enlarges the picture 2× to help find small pedestrians. HOG measures directions of local edges, and a trained classifier scores patches at multiple locations and sizes.

```python
boxes, _ = detector.detectMultiScale(
    enlarged, winStride=(8, 8), padding=(8, 8), scale=1.05
)
```

`winStride` sets the scan step in pixels. `scale` sets how much the image size changes between passes. Each match yields a rectangle described by left edge, top edge, width, and height. The code divides the enlarged coordinates by two to draw on the original frame.

![HOG output with green pedestrian boxes and red foot points, including a false detection on a tripod leg](assets/hog.jpg)

*HOG on frame.jpg. Compare the group beside the sign with the green box on the tripod leg in the foreground.*

### What the red dot means

```python
pixel_x = (left + right) // 2
pixel_y = bottom
```

The bottom centre of the box estimates where a person touches the ground. These coordinates are image pixels. A later calibration step will use known floor points to convert them to metres. A misplaced box gives a misplaced dot, which is why we compared detectors before drawing the map.

With a saved image, the script writes `detections.jpg`. With `--stream`, it reads five frames, prints a count for each, and writes the last marked frame to `live-detections.jpg`.

<!-- page -->

## V2 | How demo.py and yolox.py work together

`processor/yolox_demo/demo.py` is the script you ran on `frame.jpg`. It converts OpenCV's BGR colour order to RGB. Its `letterbox()` function shrinks 768 × 576 to 640 × 480 and adds padding below to make 640 × 640. This preserves the shapes of the people and vehicles.

```python
input_blob, letterbox_scale = letterbox(input_blob)
preds = model_net.infer(input_blob)
img = vis(preds, image, letterbox_scale)
```

### Inside model_net.infer()

`yolox.py` defines the Python class `YoloX`. The trained network and its weights live in `models/yolox.onnx`. When the class is created, `cv2.dnn.readNet()` loads the file. For each frame, `preprocess()` puts colour channels first and adds a batch dimension. `forward()` runs the network. `postprocess()` decodes candidate boxes, combines object and class scores, and suppresses overlapping duplicates within each class.

```text
One returned row = [left, top, width, height, score, class_id]
```

![YOLOX output with separate boxes for three people by the sign and both parked vehicles labeled car](assets/yolox.jpg)

*YOLOX on the same frame. The tripod leg is clear, and each of the three pedestrians by the sign has a person box.*

### Follow the white van

Its class ID was 2, which `demo.py` looks up as `car`. Its displayed score of 48.7% passed the 0.35 threshold. `vis()` divides box coordinates by the resize factor to place the label on the original image. With `--save`, the script writes `result.jpg`.

<!-- page -->

## What the five live frames tell us

`processor/yolox_demo/live_check.py` opens the RTSP stream with `cv2.VideoCapture()` and loads YOLOX once. It imports the class names and `letterbox()` from `demo.py`. The `if __name__ == '__main__'` guard in that file lets Python reuse its helpers without starting the command-line demo.

```python
ok, frame = stream.read()
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
model_input, _ = letterbox(rgb)
detections = model.infer(model_input)
counts = Counter(classes[int(row[-1])] for row in detections)
```

`ok` tells you whether the read succeeded. The underscore skips the resize factor because counting only needs class labels. For each detection, `row[-1]` selects the class ID, `classes[...]` looks up its name, and `Counter` tallies the names. The loop repeats five times and `finally` releases the stream.

| Detections | Frame 1 | Frame 2 | Frame 3 | Frame 4 | Frame 5 |
|---|---:|---:|---:|---:|---:|
| Person | 4 | 3 | 4 | 4 | 4 |
| Car | 2 | 2 | 2 | 2 | 2 |
| Truck | 1 | 1 | 1 | 1 | 1 |

The second frame had one fewer pedestrian detection. A brief miss is possible. The counts alone cannot tell us which person disappeared or whether a person left the scene. They also do not measure how fast the processor can sustain detection over time.

### What “ByteTrack ready” proved

```python
tracker = sv.ByteTrack(frame_rate=10)
```

The processor successfully created a tracker configured for the source's 10 frames per second. The live test above still counts each frame independently. The next step is to pass detections from successive frames to the same tracker and inspect the IDs it returns as people move or briefly go unseen.

### From here to the floor map

A tracked box supplies an ID and a foot point in pixels. Four known ground points will calibrate a pixel-to-floor transform. It will convert that point to floor coordinates in metres. Stream reconnection, WebSocket delivery, and the Three.js view with trails are later stages.

### Project references

The setup uses [MediaMTX](https://mediamtx.org/docs/kickoff/install), the [OpenCV sample clip](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi), and the [OpenCV Zoo YOLOX example](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox).
