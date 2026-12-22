import time, torch, numpy as np
from ultralytics import YOLO

print("CUDA:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))

model = YOLO(r"runs\KRSRI_YOLOv8n-2\weights\best.pt")
img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

for _ in range(10):  # warm-up
    model.predict(img, imgsz=640, device=0, verbose=False)

N = 100
t = time.time()
for _ in range(N):
    r = model.predict(img, imgsz=640, device=0, verbose=False)
dt = time.time() - t

print(f"FPS model saja: {N/dt:.1f}")
print("Rincian:", r[0].speed)