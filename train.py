
from ultralytics import YOLO
from pathlib import Path
import torch

# Lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent

# Lokasi dataset
DATA_YAML = BASE_DIR / "Dataset KRSRI 2024 -2-.v4i.yolov8" / "data.yaml"

# Lokasi checkpoint terakhir
LAST_MODEL = BASE_DIR / "runs" / "KRSRI_YOLOv8n" / "weights" / "last.pt"

# Periksa dataset
if not DATA_YAML.exists():
    raise FileNotFoundError(f"data.yaml tidak ditemukan: {DATA_YAML}")

# Periksa checkpoint
if not LAST_MODEL.exists():
    raise FileNotFoundError(f"last.pt tidak ditemukan: {LAST_MODEL}")

# Periksa GPU
if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia!")

print("================================")
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Checkpoint:", LAST_MODEL)
print("================================")

# Load checkpoint terakhir
model = YOLO(str(LAST_MODEL))

# Lanjutkan training
results = model.train(
    resume=True
)

print("Training selesai!")
