"""
03_convert_class_id.py
======================
Remaps class IDs in YOLO annotation files (.txt):
- Merges vehicle classes ('0' car, '2' truck, '3' bus) -> ID 0 (vehicle/car)
- '1' motorbike -> ID 1
- '4' green light -> ID 2
- '5' red light -> ID 3
- '6' yellow light -> ID 4
"""

import glob
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "gop_2_dataset"

OLD_TO_NEW_MAPPING = {
    '0': '0',  # car
    '2': '0',  # truck -> car
    '3': '0',  # bus -> car
    '1': '1',  # motorbike
    '4': '2',  # green light -> 2
    '5': '3',  # red light -> 3
    '6': '4'   # yellow light -> 4
}


def main():
    print("--- Remapping Class IDs in Label Files ---")

    for split in ["train", "valid", "test"]:
        label_dir = DATASET_DIR / split / "labels"

        if not label_dir.exists():
            print(f"Skipping missing split folder: {label_dir}")
            continue

        label_files = glob.glob(os.path.join(str(label_dir), "*.txt"))
        print(f"Processing {len(label_files)} label files in '{split}' split...")

        for file_path in label_files:
            with open(file_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue

                old_class_id = parts[0]

                if old_class_id in OLD_TO_NEW_MAPPING:
                    new_class_id = OLD_TO_NEW_MAPPING[old_class_id]
                    new_line = " ".join([new_class_id] + parts[1:]) + "\n"
                    new_lines.append(new_line)

            with open(file_path, "w", encoding="utf-8") as f:
                f.writelines(new_lines)

    print("--- Class ID remapping complete! Ensure data.yaml is updated accordingly. ---")


if __name__ == "__main__":
    main()
