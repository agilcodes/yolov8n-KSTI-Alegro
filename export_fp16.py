
from ultralytics import YOLO
from pathlib import Path

# Model hasil training
MODEL_PATH = Path(
    r"D:\alegro\runs\KRSRI_YOLOv8n-2\weights\best.pt"
)

model = YOLO(str(MODEL_PATH))

print("Memulai export YOLOv8n ke NCNN FP16...")

export_path = model.export(
    format="ncnn",
    imgsz=640,
    quantize=16,
    device="cpu"
)

print("Export selesai!")
print("Lokasi model:", export_path)
