"""
05_roi_config.py
================
Interactive GUI tool for selecting ROI (Region of Interest) boundaries:
- Vehicle Detection Polygon ROI
- Traffic Light Detection Polygon ROI
- Stop Line Coordinates (2 points)

Exports configuration to `roi_config_polygon_2pts.json`.
"""

import json
from pathlib import Path
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_PATH = BASE_DIR / "video.mp4"
DEFAULT_CONFIG_PATH = BASE_DIR / "roi_config_polygon_2pts.json"

# Global state for GUI interaction
roi_polygon_points = []
stop_line_coords = []
current_roi_type = None


def mouse_callback(event, x, y, flags, param):
    global stop_line_coords, roi_polygon_points, current_roi_type

    frame_copy = param["frame_copy"].copy()
    window_name = param["window_name"]

    if event == cv2.EVENT_LBUTTONDOWN:
        if current_roi_type == "STOP_LINE":
            if len(stop_line_coords) < 2:
                stop_line_coords.append((x, y))
                print(f"Stop Line Point {len(stop_line_coords)} selected: ({x}, {y})")

                temp_frame = param["frame_copy"].copy()
                for coord in stop_line_coords:
                    cv2.circle(temp_frame, coord, 5, (0, 0, 255), -1)

                if len(stop_line_coords) == 2:
                    cv2.line(temp_frame, stop_line_coords[0], stop_line_coords[1], (0, 255, 255), 2)
                    cv2.putText(temp_frame, "STOP LINE SELECTED", (50, stop_line_coords[0][1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow(window_name, temp_frame)

        elif current_roi_type in ["VEHICLE_ROI", "RED_LIGHT_ROI"]:
            roi_polygon_points.append((x, y))
            print(f"Point {len(roi_polygon_points)} added: ({x}, {y})")

            if len(roi_polygon_points) > 1:
                pts = np.array(roi_polygon_points, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame_copy, [pts], False, (0, 255, 0), 2)

            cv2.circle(frame_copy, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow(window_name, frame_copy)


def select_polygon_roi(window_name: str, frame: np.ndarray, roi_type: str) -> list:
    global roi_polygon_points, current_roi_type
    roi_polygon_points = []
    current_roi_type = roi_type

    print(f"\n--- SELECT {roi_type} ---")
    print("Left-click to add polygon vertices. Press 'q' when finished.")

    temp_frame = frame.copy()
    cv2.imshow(window_name, temp_frame)
    cv2.setMouseCallback(window_name, mouse_callback, {"frame_copy": temp_frame, "window_name": window_name})

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyWindow(window_name)

    if len(roi_polygon_points) >= 3:
        final_frame = frame.copy()
        pts = np.array(roi_polygon_points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(final_frame, [pts], True, (0, 255, 0), 2)
        cv2.imshow("Final Selected ROI", final_frame)
        cv2.waitKey(500)
        cv2.destroyWindow("Final Selected ROI")
        print(f"ROI ({roi_type}) configured with {len(roi_polygon_points)} vertices.")
        return roi_polygon_points
    else:
        print(f"Invalid ROI ({roi_type}): Needs at least 3 points.")
        return None


def select_roi_and_save(video_path: Path, output_json_path: Path):
    global stop_line_coords, current_roi_type

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Unable to open video source at {video_path}")
        return

    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Error: Unable to read first video frame.")
        return

    config_data = {}

    # 1. Vehicle Detection ROI
    vehicle_roi_points = select_polygon_roi("Select VEHICLE DETECT ROI", frame, "VEHICLE_ROI")
    if vehicle_roi_points is None:
        print("Vehicle ROI selection cancelled.")
        return
    config_data["VEHICLE_DETECT_ROI_POLYGON"] = vehicle_roi_points

    # 2. Red Light Detection ROI
    red_light_roi_points = select_polygon_roi("Select RED LIGHT DETECT ROI", frame, "RED_LIGHT_ROI")
    if red_light_roi_points is None:
        print("No Red Light ROI selected. Using bounding box of Vehicle ROI as default.")
        x_coords = [p[0] for p in vehicle_roi_points]
        y_coords = [p[1] for p in vehicle_roi_points]
        config_data["RED_LIGHT_DETECT_ROI_POLYGON"] = [
            (min(x_coords), min(y_coords)),
            (max(x_coords), min(y_coords)),
            (max(x_coords), max(y_coords)),
            (min(x_coords), max(y_coords))
        ]
    else:
        config_data["RED_LIGHT_DETECT_ROI_POLYGON"] = red_light_roi_points

    # 3. Stop Line Selection (2 Points)
    print("\nStep 3: Click TWICE to mark start and end of STOP LINE. Press 'q' to use default.")
    stop_line_coords = []
    current_roi_type = "STOP_LINE"

    temp_frame = frame.copy()
    pts_v = np.array(config_data["VEHICLE_DETECT_ROI_POLYGON"], np.int32).reshape((-1, 1, 2))
    cv2.polylines(temp_frame, [pts_v], True, (255, 0, 255), 2)
    pts_r = np.array(config_data["RED_LIGHT_DETECT_ROI_POLYGON"], np.int32).reshape((-1, 1, 2))
    cv2.polylines(temp_frame, [pts_r], True, (255, 255, 0), 2)

    cv2.imshow("Select STOP LINE (2 Points)", temp_frame)
    cv2.setMouseCallback("Select STOP LINE (2 Points)", mouse_callback,
                         {"frame_copy": temp_frame, "window_name": "Select STOP LINE (2 Points)"})

    while len(stop_line_coords) < 2:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cv2.destroyWindow("Select STOP LINE (2 Points)")

    if len(stop_line_coords) < 2:
        print("Defaulting stop line coordinates.")
        config_data["STOP_LINE_COORDS"] = [200, 440, 800, 440]
    else:
        x1, y1 = stop_line_coords[0]
        x2, y2 = stop_line_coords[1]
        config_data["STOP_LINE_COORDS"] = [x1, y1, x2, y2]

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=4)

    print(f"\nConfiguration successfully saved to {output_json_path}")


if __name__ == "__main__":
    select_roi_and_save(DEFAULT_VIDEO_PATH, DEFAULT_CONFIG_PATH)
