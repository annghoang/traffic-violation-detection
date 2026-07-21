# Traffic Light & Red Light Violation Detection

> Real-time traffic monitoring, vehicle tracking, traffic light status classification, and red light violation detection using YOLOv11 and OpenCV.

---

## 📌 Project Overview

This project provides an end-to-end computer vision pipeline for automated traffic light monitoring and red-light violation detection. Given a camera stream or video file, the system tracks vehicles and traffic light states in real time. When a vehicle crosses a configured stop line while the red light is active, the system tags the violation and automatically saves cropped vehicle snapshot evidence along with full-frame images into an `Output/` folder.

Dataset and model weights are hosted on Hugging Face:
- 📊 **HuggingFace Dataset**: [annghoang/traffic-violation-detection](https://huggingface.co/datasets/annghoang/traffic-violation-detection)

---

## ✨ Features

- **Dataset Merging & Re-mapping**: Merges multi-source YOLO datasets (vehicles & traffic lights) into unified class IDs.
- **Data Cleaning & Filtering**: Eliminates missing labels, out-of-bounds coordinates, and outlier box sizes.
- **Image Preprocessing & Augmentation**: Non-local means denoising, Gaussian smoothing, random brightness, rotation, flipping, and targeted augmentation for rare classes.
- **Interactive ROI & Stop Line Selection GUI**: Point-and-click interface (`05_roi_config.py`) to easily draw:
  - Vehicle Detection Region of Interest (Polygon)
  - Traffic Light Detection Region of Interest (Polygon)
  - Stop Line Coordinates (2-point line)
- **Real-Time Detection & Evidence Capture**: Multi-object tracking (ByteTrack / YOLOv11 track) with hysteresis filtering for red/green light states and automated evidence snapshot capturing.

---

## 📂 Project Structure

```text
Project/
├── Code/
│   ├── 01_merge_datasets.py     # Merges multi-source YOLO datasets into unified structure
│   ├── 02_data_cleaning.py      # Cleans CSV label exports and filters invalid bounding boxes
│   ├── 03_convert_class_id.py   # Remaps class IDs across text label files
│   ├── 04_preprocessing.py      # Applies image enhancement, rotation & augmentations
│   ├── 05_roi_config.py         # GUI tool to configure vehicle ROI, light ROI & stop line
│   └── 06_run_detection.py      # Main real-time vehicle tracking & violation detection script
├── main.py                      # Root entry point running the detection pipeline
├── best_n.pt                    # Trained YOLOv11 model weights (gitignored / hosted on HF)
├── video.mp4                    # Test video file (gitignored / hosted on HF)
├── .gitignore                   # Excludes datasets, model weights, and media files
└── README.md                    # Project documentation
```

---

## 🛠️ Installation & Requirements

### Prerequisites

- Python 3.10+
- PyTorch with CUDA support (recommended for GPU acceleration)

### Dependencies

Install required Python libraries:

```bash
pip install ultralytics opencv-python pandas scikit-learn numpy tqdm huggingface_hub
```

---

## 🚀 Quick Start & Workflow

### 1. (Optional) Data Preparation & Preprocessing

If you are training or extending the dataset:

```bash
# 1. Merge vehicle and traffic light datasets
python Code/01_merge_datasets.py

# 2. Clean exported CSV data and annotations
python Code/02_data_cleaning.py

# 3. Remap class IDs to unified schema
python Code/03_convert_class_id.py

# 4. Run preprocessing & data augmentation
python Code/04_preprocessing.py
```

### 2. Interactive ROI Configuration

Run the GUI configuration tool to define ROI areas for your camera setup:

```bash
python Code/05_roi_config.py
```

- **Vehicle ROI**: Left-click to add polygon points. Press `q` when finished.
- **Traffic Light ROI**: Left-click to add polygon points. Press `q` when finished.
- **Stop Line**: Left-click twice to select the start and end of the stop line. Press `q` to finish.

The setup will be saved to `roi_config_polygon_2pts.json`.

### 3. Run Real-Time Violation Detection

To run the main detection pipeline:

```bash
python main.py
# or
python Code/06_run_detection.py
```

When a violation occurs:
- The vehicle bounding box turns red.
- A cropped image of the vehicle (`id<TRACK_ID>_<TIMESTAMP>_crop.jpg`) and full frame evidence (`id<TRACK_ID>_<TIMESTAMP>_full.jpg`) are saved into `Output/`.

---

## 📦 Cloud Dataset Storage

The 3.6 GB dataset is hosted on Hugging Face Hub:
👉 [https://huggingface.co/datasets/annghoang/traffic-violation-detection](https://huggingface.co/datasets/annghoang/traffic-violation-detection)

To download the dataset using Python:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="annghoang/traffic-violation-detection",
    repo_type="dataset",
    local_dir="dataset"
)
```

---

## 📄 License

This project was developed for educational purposes as part of the **CPV301** course.
