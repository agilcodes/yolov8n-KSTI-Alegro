
from ultralytics import YOLO
from pathlib import Path

# ==================================
# KONFIGURASI
# ==================================

MODEL_PATH = Path(
    r"D:\alegro\runs\KRSRI_YOLOv8n-2\weights\best.pt"
)

DATA_YAML = Path(
    r"D:\alegro\Dataset KRSRI 2024 -2-.v4i.yolov8\data.yaml"
)

IMAGE_SIZE = 640

# ==================================
# EXPORT INT8
# ==================================

print("Loading YOLOv8n model...")

model = YOLO(str(MODEL_PATH))

print("Memulai export ONNX INT8...")
print("Calibration dataset:", DATA_YAML)

export_path = model.export(
    format="onnx",
    quantize=8,
    data=str(DATA_YAML),
    imgsz=IMAGE_SIZE,
    fraction=1.0,
    device="cpu"
)

print("\nExport selesai!")
print("Lokasi model:", export_path)

print("Ukuran model:")
print(f"{Path(export_path).stat().st_size / (1024 * 1024):.2f} MB")
