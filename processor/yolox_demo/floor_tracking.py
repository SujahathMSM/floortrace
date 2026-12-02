import cv2
import numpy as np
import supervision as sv

from demo import classes


camera = np.float32([(258, 213), (702, 238), (684, 452), (170, 258)])
map_corners = np.float32([(0, 0), (100, 0), (100, 100), (0, 100)])
camera_to_map = cv2.getPerspectiveTransform(camera, map_corners)


def map_position(foot_x, foot_y):
    if cv2.pointPolygonTest(camera, (foot_x, foot_y), False) < 0:
        return None
    foot = np.float32([[[foot_x, foot_y]]])
    return cv2.perspectiveTransform(foot, camera_to_map)[0, 0]

def pedestrian_detections(rows, scale):
    boxes = []
    scores = []

    for left, top, width, height, score, class_id in rows:
        if classes[int(class_id)] == "person":
            right = left + width
            bottom = top + height
            boxes.append([left, top, right, bottom])
            scores.append(score)

    if not boxes:
        return sv.Detections.empty()

    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32) / scale,
        confidence=np.asarray(scores, dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int),  # YOLOX class 0 is person
    )
