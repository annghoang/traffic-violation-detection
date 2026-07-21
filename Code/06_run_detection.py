"""
06_run_detection.py
===================
Main real-time detection script:
- Preprocesses frames (letterbox 640, denoise, sharpen)
- Tracks vehicles and traffic lights using YOLOv11 tracking
- Monitors traffic light state (Red / Green hysteresis filter)
- Detects red-light violations (vehicles crossing the stop line during red light)
- Captures vehicle crop and full-frame evidence images into `Output/`
"""

import json
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_WEIGHTS = BASE_DIR / "best_n.pt"
VIDEO_PATH = BASE_DIR / "video.mp4"
CONFIG_FILE = BASE_DIR / "roi_config_polygon_2pts.json"
VIOLATION_OUTPUT_DIR = BASE_DIR / "Output"

# Confidence thresholds
LIGHT_CONF_THRESHOLD = 0.5
VEHICLE_CONF_THRESHOLD = 0.6
CONFIDENCE_THRESHOLD = min(LIGHT_CONF_THRESHOLD, VEHICLE_CONF_THRESHOLD)

CAR_CLASS_ID = 0
MOTORBIKE_CLASS_ID = 1
GREEN_LIGHT_CLASS_ID = 2
RED_LIGHT_CLASS_ID = 3

CLASSES_TO_TRACK = [CAR_CLASS_ID, MOTORBIKE_CLASS_ID, RED_LIGHT_CLASS_ID, GREEN_LIGHT_CLASS_ID]
ALL_CLASS_NAMES = ['car', 'motorbike', 'green', 'red', 'yellow']
VIOLATION_THRESHOLD = 20

# Hysteresis detection for light state
RED_LIGHT_DETECTION_HISTORY_SIZE = 5
RED_LIGHT_MIN_DETECTIONS = 3
GREEN_LIGHT_MIN_DETECTIONS = 3

red_light_history = []
green_light_history = []


def preprocess_frame_for_infer(frame_bgr: np.ndarray, target: int = 640):
    """Letterbox resize, denoise, and sharpen input frame."""
    orig_h, orig_w = frame_bgr.shape[:2]
    r = min(target / orig_h, target / orig_w)
    new_w, new_h = int(round(orig_w * r)), int(round(orig_h * r))
    img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = (target - new_h) // 2
    bottom = target - new_h - top
    left = (target - new_w) // 2
    right = target - new_w - left

    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             borderType=cv2.BORDER_CONSTANT, value=(114, 114, 114))

    img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    img = cv2.filter2D(img, -1, kernel)

    return img, r, (left, top), (orig_h, orig_w)


def check_violation(vehicle_center_y: float, stop_line_y: float, red_light_active: bool, threshold: float) -> bool:
    """Returns True if vehicle center crosses stop line while red light is active."""
    if not red_light_active:
        return False
    return vehicle_center_y < stop_line_y - threshold


def capture_violation_image(frame: np.ndarray, track_id: int, x1: int, y1: int, x2: int, y2: int, output_dir: Path):
    """Saves cropped vehicle snapshot and full evidence frame."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename_base = f"id{track_id}_{timestamp}"

    padding = 50
    x1_crop = max(0, x1 - padding)
    y1_crop = max(0, y1 - padding)
    x2_crop = min(frame.shape[1], x2 + padding)
    y2_crop = min(frame.shape[0], y2 + padding)

    cropped_img = frame[y1_crop:y2_crop, x1_crop:x2_crop]

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"{filename_base}_crop.jpg"), cropped_img)
    cv2.imwrite(str(output_dir / f"{filename_base}_full.jpg"), frame)

    print(f"Captured VIOLATION snapshot for vehicle track ID #{track_id}")


def main():
    print("--- Starting Traffic Light & Red Light Violation Detection ---")

    if not CONFIG_FILE.exists():
        print(f"Error: Config file {CONFIG_FILE} not found. Please run 05_roi_config.py first.")
        sys.exit(1)

    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    vehicle_roi_polygon = np.array(config_data.get("VEHICLE_DETECT_ROI_POLYGON", []), np.int32)
    red_light_roi_polygon = np.array(config_data.get("RED_LIGHT_DETECT_ROI_POLYGON", []), np.int32)
    stop_line_coords = config_data.get("STOP_LINE_COORDS", [200, 440, 800, 440])
    y_stop_line = int((stop_line_coords[1] + stop_line_coords[3]) / 2)

    VIOLATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        model = YOLO(str(MODEL_WEIGHTS))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        sys.exit(1)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"Error: Cannot open video file at {VIDEO_PATH}")
        sys.exit(1)

    red_light_active = False
    captured_violations = set()

    print("Running detection pipeline. Press 'q' to exit GUI preview.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_pre, r, (left, top), (orig_h, orig_w) = preprocess_frame_for_infer(frame, target=640)

        results = model.track(frame_pre, persist=True, classes=CLASSES_TO_TRACK,
                              conf=CONFIDENCE_THRESHOLD, verbose=False, imgsz=640)

        boxes = results[0].boxes if len(results) > 0 else []

        # Draw ROI Polylines
        if vehicle_roi_polygon.size > 0:
            cv2.polylines(frame, [vehicle_roi_polygon.reshape((-1, 1, 2))], True, (255, 0, 255), 2)
        if red_light_roi_polygon.size > 0:
            cv2.polylines(frame, [red_light_roi_polygon.reshape((-1, 1, 2))], True, (255, 255, 0), 2)
        if len(stop_line_coords) == 4:
            cv2.line(frame, (stop_line_coords[0], stop_line_coords[1]),
                     (stop_line_coords[2], stop_line_coords[3]), (0, 0, 255), 2)

        # Light Detection Filtering
        current_frame_red = False
        current_frame_green = False

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = box.conf[0].item()

                if cls_id == RED_LIGHT_CLASS_ID and conf >= LIGHT_CONF_THRESHOLD:
                    current_frame_red = True
                elif cls_id == GREEN_LIGHT_CLASS_ID and conf >= LIGHT_CONF_THRESHOLD:
                    current_frame_green = True

        red_light_history.append(current_frame_red)
        green_light_history.append(current_frame_green)

        if len(red_light_history) > RED_LIGHT_DETECTION_HISTORY_SIZE:
            red_light_history.pop(0)
            green_light_history.pop(0)

        if red_light_history.count(True) >= RED_LIGHT_MIN_DETECTIONS:
            red_light_active = True
        elif green_light_history.count(True) >= GREEN_LIGHT_MIN_DETECTIONS:
            red_light_active = False

        # Vehicle Tracking & Violation Detection
        if boxes is not None and len(boxes) > 0 and boxes.id is not None:
            for box, track_id in zip(boxes, boxes.id.tolist()):
                cls_id = int(box.cls[0])
                conf = box.conf[0].item()

                if cls_id in [CAR_CLASS_ID, MOTORBIKE_CLASS_ID] and conf >= VEHICLE_CONF_THRESHOLD:
                    # Unpack coordinates back to original frame
                    x1_box, y1_box, x2_box, y2_box = box.xyxy[0].tolist()
                    x1 = int((x1_box - left) / r)
                    y1 = int((y1_box - top) / r)
                    x2 = int((x2_box - left) / r)
                    y2 = int((y2_box - top) / r)

                    center_y = int((y1 + y2) / 2)
                    center_x = int((x1 + x2) / 2)

                    # Check violation
                    is_violating = check_violation(center_y, y_stop_line, red_light_active, VIOLATION_THRESHOLD)

                    box_color = (0, 255, 0)
                    if is_violating:
                        box_color = (0, 0, 255)
                        if track_id not in captured_violations:
                            captured_violations.add(track_id)
                            capture_violation_image(frame, int(track_id), x1, y1, x2, y2, VIOLATION_OUTPUT_DIR)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    label = f"ID:{int(track_id)} {ALL_CLASS_NAMES[cls_id]} {conf:.2f}"
                    cv2.putText(frame, label, (x1, max(0, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # Status text overlay
        light_status = "RED LIGHT ACTIVE" if red_light_active else "GREEN / NORMAL LIGHT"
        status_color = (0, 0, 255) if red_light_active else (0, 255, 0)
        cv2.putText(frame, f"STATUS: {light_status}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        cv2.imshow("Red Light Violation Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detection pipeline terminated.")


if __name__ == "__main__":
    main()
