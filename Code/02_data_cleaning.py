"""
02_data_cleaning.py
===================
Performs data cleaning on dataset annotations exported in CSV format:
- Handles missing values (NaN)
- Encodes class names to class IDs
- Filters invalid bounding boxes outside normalized range [0, 1]
- Filters outlier bounding boxes (too small or too large)
- Exports cleaned annotations to cleaned_data.csv
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "gop_2_dataset"
FILE_PATH = DATASET_DIR / "data.csv"


def main():
    print("--- Starting Data Cleaning ---")

    if not FILE_PATH.exists():
        print(f"Error: Annotation file not found at {FILE_PATH}")
        sys.exit(1)

    try:
        data = pd.read_csv(FILE_PATH)
        print(f"Loaded raw dataset ({len(data)} rows). Preview:")
        print(data.head())
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)

    data_original_count = len(data)

    # 1. Handle Missing Values
    data = data.dropna(how="all")
    data = data.ffill().bfill()

    # 2. Normalize Class ID if necessary
    if "class_name" in data.columns and "class_id" not in data.columns:
        le = LabelEncoder()
        data["class_id"] = le.fit_transform(data["class_name"])
        id_to_name = dict(zip(le.transform(le.classes_), le.classes_))
        print("Mapping class_name -> class_id:")
        print(id_to_name)

    data = data.dropna(subset=["class_name", "class_id"])
    data = data.drop_duplicates()

    # 3. Filter Valid Bounding Boxes [0, 1]
    valid_cols = ["x_center", "y_center", "width", "height"]
    if all(col in data.columns for col in valid_cols):
        for col in valid_cols:
            data = data[(data[col] >= 0) & (data[col] <= 1)]

        # 4. Remove Outliers (boxes too small or too large)
        data = data[(data["width"] > 0.005) & (data["height"] > 0.005)]
        data = data[(data["width"] < 0.95) & (data["height"] < 0.95)]

    cleaned_count = len(data)
    print(f"Cleaning complete. Removed {data_original_count - cleaned_count} labels.")

    if "class_name" in data.columns:
        print("\nClass distribution after cleaning:")
        print(data["class_name"].value_counts())

    if "split" in data.columns:
        print("\nData split ratio:")
        print(data["split"].value_counts(normalize=True))

    output_path = DATASET_DIR / "cleaned_data.csv"
    data.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nCleaned dataset saved to {output_path}")


if __name__ == "__main__":
    main()
