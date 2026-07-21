"""
04_preprocessing.py
===================
Applies image preprocessing and data augmentation:
- Denoising (Non-Local Means) and Gaussian smoothing
- Random brightness and contrast adjustment
- Horizontal flip and rotation (updating YOLO bounding boxes)
- Data augmentation for rare classes (rare light/vehicle instances)
- Resizing images to 640x640 target resolution
"""

import os
import random
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "gop_2_dataset"
OUTPUT_DIR = BASE_DIR / "dataset" / "preprocessed_dataset"

SUBSETS = ["train", "valid", "test"]
TARGET_SIZE = (640, 640)
RARE_CLASSES = [2, 3, 4]
AUG_PER_IMAGE = 5


def adjust_brightness(image: np.ndarray) -> np.ndarray:
    """Randomly adjusts contrast and brightness."""
    alpha = random.uniform(0.6, 1.4)
    beta = random.randint(-40, 40)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def flip_image_and_boxes(image: np.ndarray, boxes: list) -> tuple:
    """Flips image horizontally and updates YOLO bounding box coordinates."""
    flipped_img = cv2.flip(image, 1)
    flipped_boxes = []
    for b in boxes:
        cls_id, x, y, w, h = b
        x = 1.0 - x
        flipped_boxes.append([cls_id, x, y, w, h])
    return flipped_img, flipped_boxes


def rotate_image_and_boxes(image: np.ndarray, boxes: list, angle: float) -> tuple:
    """Rotates image and updates corresponding YOLO bounding box coordinates."""
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])

    nW = int((h * sin_a) + (w * cos_a))
    nH = int((h * cos_a) + (w * sin_a))

    M[0, 2] += (nW / 2) - cx
    M[1, 2] += (nH / 2) - cy

    rotated_img = cv2.warpAffine(image, M, (nW, nH), borderMode=cv2.BORDER_REFLECT)

    new_boxes = []
    for b in boxes:
        cls_id, x, y, bw, bh = b
        x1 = (x - bw / 2) * w
        y1 = (y - bh / 2) * h
        x2 = (x + bw / 2) * w
        y2 = (y + bh / 2) * h

        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        corners = np.hstack([corners, np.ones((4, 1))])
        new_corners = M.dot(corners.T).T

        x_min, y_min = np.min(new_corners[:, 0]), np.min(new_corners[:, 1])
        x_max, y_max = np.max(new_corners[:, 0]), np.max(new_corners[:, 1])

        new_x = max(0.0, min(1.0, (x_min + x_max) / 2 / nW))
        new_y = max(0.0, min(1.0, (y_min + y_max) / 2 / nH))
        new_w = max(0.0, min(1.0, (x_max - x_min) / nW))
        new_h = max(0.0, min(1.0, (y_max - y_min) / nH))

        new_boxes.append([cls_id, new_x, new_y, new_w, new_h])

    return rotated_img, new_boxes


def denoise_image(image: np.ndarray) -> np.ndarray:
    """Applies Fast Non-Local Means Denoising."""
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)


def smooth_image(image: np.ndarray) -> np.ndarray:
    """Applies Gaussian blur."""
    return cv2.GaussianBlur(image, (5, 5), 0)


def read_yolo_labels(label_path: Path) -> list:
    """Reads YOLO format labels."""
    boxes = []
    if label_path.exists():
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    boxes.append([int(parts[0])] + list(map(float, parts[1:])))
    return boxes


def save_yolo_labels(label_path: Path, boxes: list):
    """Saves YOLO format labels."""
    with open(label_path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")


def main():
    print("--- Starting Preprocessing and Data Augmentation ---")

    for subset in SUBSETS:
        (OUTPUT_DIR / subset / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / subset / "labels").mkdir(parents=True, exist_ok=True)

    total_images = 0
    augmented_images = 0

    for subset in SUBSETS:
        src_img_dir = DATASET_DIR / subset / "images"
        src_label_dir = DATASET_DIR / subset / "labels"
        dest_img_dir = OUTPUT_DIR / subset / "images"
        dest_label_dir = OUTPUT_DIR / subset / "labels"

        if not src_img_dir.exists():
            print(f"Skipping {subset} (images directory missing)")
            continue

        image_files = [f for f in os.listdir(src_img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        print(f"\nProcessing {len(image_files)} images in '{subset}'...")

        for img_name in tqdm(image_files, desc=f"Processing {subset}"):
            img_path = src_img_dir / img_name
            label_path = src_label_dir / f"{img_path.stem}.txt"

            image = cv2.imread(str(img_path))
            if image is None:
                continue

            boxes = read_yolo_labels(label_path)

            # Preprocessing pipeline
            image = denoise_image(image)
            image = smooth_image(image)
            image = adjust_brightness(image)

            if random.random() >= 0.5:
                angle = random.uniform(-20, 20)
                image, boxes = rotate_image_and_boxes(image, boxes, angle)

            if random.random() < 0.5:
                image, boxes = flip_image_and_boxes(image, boxes)

            image = cv2.resize(image, TARGET_SIZE)

            # Rare class augmentation for training split
            if subset == "train" and any(b[0] in RARE_CLASSES for b in boxes):
                for i in range(AUG_PER_IMAGE):
                    aug_img, aug_boxes = image.copy(), boxes.copy()

                    if random.random() < 0.5:
                        aug_img, aug_boxes = flip_image_and_boxes(aug_img, aug_boxes)
                    if random.random() < 0.7:
                        angle = random.uniform(-15, 15)
                        aug_img, aug_boxes = rotate_image_and_boxes(aug_img, aug_boxes, angle)

                    aug_img = adjust_brightness(aug_img)
                    aug_img = cv2.resize(aug_img, TARGET_SIZE)

                    aug_name = f"{img_path.stem}_aug{i}.jpg"
                    cv2.imwrite(str(dest_img_dir / aug_name), aug_img)
                    save_yolo_labels(dest_label_dir / f"{img_path.stem}_aug{i}.txt", aug_boxes)
                    augmented_images += 1

            save_img_path = dest_img_dir / img_name
            save_label_path = dest_label_dir / f"{img_path.stem}.txt"

            cv2.imwrite(str(save_img_path), image)
            save_yolo_labels(save_label_path, boxes)

            total_images += 1

    print(f"\nCompleted! Processed {total_images} images, created {augmented_images} augmented images. Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
