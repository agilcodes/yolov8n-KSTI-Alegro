from ultralytics import YOLO

# Load trained model
model = YOLO(
    r"D:\alegro\runs\KRSRI_YOLOv8n-2\weights\best.pt"
)

print("Memulai export YOLOv8 ke NCNN...")

export_path = model.export(
    format="ncnn",
    imgsz=640,
    device="cpu"
)

print("Export selesai!")
print("Lokasi model NCNN:", export_path)