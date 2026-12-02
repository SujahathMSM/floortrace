import argparse
import cv2

parser = argparse.ArgumentParser()
parser.add_argument("--stream", help="RTSP camera address")
args = parser.parse_args()

detector = cv2.HOGDescriptor()
detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def mark_people(frame):
    enlarged = cv2.resize(frame, None, fx=2, fy=2)
    boxes, _ = detector.detectMultiScale(
        enlarged, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    for x, y, w, h in boxes:
        left, top = x // 2, y // 2
        right, bottom = (x + w) // 2, (y + h) // 2
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 220, 0), 2)
        cv2.circle(frame, ((left + right) // 2, bottom), 4, (0, 0, 255), -1)
    return len(boxes)


if args.stream:
    stream = cv2.VideoCapture(
        args.stream, cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
         cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000],
    )
    try:
        if not stream.isOpened():
            raise SystemExit("Could not connect to the RTSP stream.")
        for number in range(1, 6):
            ok, frame = stream.read()
            if not ok:
                raise SystemExit(f"Could not read frame {number}.")
            count = mark_people(frame)
            print(f"Frame {number}/5: {count} pedestrian detections", flush=True)
    finally:
        stream.release()
    output = "live-detections.jpg"
else:
    frame = cv2.imread("frame.jpg")
    if frame is None:
        raise SystemExit("Could not open frame.jpg.")
    print(f"Pedestrian detections: {mark_people(frame)}")
    output = "detections.jpg"

if not cv2.imwrite(output, frame):
    raise SystemExit(f"Could not save {output}.")
print(f"Saved {output}")
