"""
01_merge_datasets.py
====================
Merges multiple YOLO-formatted sub-datasets (e.g. vehicles dataset & traffic light dataset)
into a single unified dataset structure with remapped class IDs.

Default Mapping:
- Vehicles (Dataset 1): ID 0 (car), ID 1 (motorbike), ID 2 (truck), ID 3 (bus)
- Traffic Lights (Dataset 2): ID 0 (green) -> 4, ID 1 (red) -> 5, ID 2 (yellow) -> 6
"""

import os
import shutil
from pathlib import Path

# Paths relative to project root
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = DATASET_DIR / "gop_2_dataset"

SUBSETS = ["train", "valid", "test"]

REMAP_MAPS = {
    "D1": {0: 0, 1: 1, 2: 2, 3: 3},  # Vehicles (IDs 0-3 kept as-is)
    "D2": {0: 4, 1: 5, 2: 6}         # Traffic lights (IDs 0-2 -> 4-6)
}

DATASET_CONFIGS = [
    {"name": "D1", "path": DATASET_DIR / "KLTN-vehicles.v1i.yolov11"},
    {"name": "D2", "path": DATASET_DIR / "traffic light.v1i.yolov11"}
]


def process_and_copy(dataset_name: str, src_label_dir: Path, dest_label_dir: Path,
                     src_image_dir: Path, dest_image_dir: Path, remap_map: dict) -> int:
    """Processes label files, remaps class IDs, and copies corresponding images."""
    count = 0
    if not src_label_dir.exists():
        return 0

    for filename in os.listdir(src_label_dir):
        if filename.endswith(".txt"):
            base_name = os.path.splitext(filename)[0]

            img_filename = f"{base_name}.png"
            if not (src_image_dir / img_filename).exists():
                img_filename = f"{base_name}.jpg"

            src_label_path = src_label_dir / filename
            dest_label_path = dest_label_dir / f"{dataset_name}_{filename}"
            src_image_path = src_image_dir / img_filename
            dest_image_path = dest_image_dir / f"{dataset_name}_{img_filename}"

            new_lines = []
            with open(src_label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    old_id = int(parts[0])

                    if old_id in remap_map:
                        new_id = remap_map[old_id]
                        new_line = f"{new_id} {' '.join(parts[1:])}\n"
                        new_lines.append(new_line)

            if new_lines:
                with open(dest_label_path, "w", encoding="utf-8") as f:
                    f.writelines(new_lines)

                if src_image_path.exists():
                    shutil.copy(src_image_path, dest_image_path)
                    count += 1
                else:
                    print(f"Warning: Image not found: {src_image_path}")

    return count


def main():
    print("--- Starting Dataset Merging (Train, Valid, Test) ---")

    for subset in SUBSETS:
        (OUTPUT_DIR / subset / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / subset / "labels").mkdir(parents=True, exist_ok=True)

    total_images = 0

    for subset in SUBSETS:
        print(f"\nProcessing subset: {subset.upper()}")
        for config in DATASET_CONFIGS:
            dataset_name = config["name"]
            dataset_path = config["path"]
            remap_map = REMAP_MAPS[dataset_name]

            src_label_dir = dataset_path / subset / "labels"
            src_image_dir = dataset_path / subset / "images"
            dest_label_dir = OUTPUT_DIR / subset / "labels"
            dest_image_dir = OUTPUT_DIR / subset / "images"

            count = process_and_copy(
                dataset_name,
                src_label_dir, dest_label_dir,
                src_image_dir, dest_image_dir,
                remap_map
            )
            total_images += count
            print(f"Dataset {dataset_name}: Merged {count} items into {subset}.")

    print(f"\n--- Merging Completed! Total images processed: {total_images} ---")


if __name__ == "__main__":
    main()
