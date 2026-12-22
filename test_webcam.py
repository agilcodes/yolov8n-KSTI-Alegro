from ultralytics import YOLO
import cv2, time, threading
from pathlib import Path

# ==================================
# KONFIGURASI
# ==================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "runs" / "KRSRI_YOLOv8n-2" / "weights" / "best.pt"

CAMERA_ID = 1
CONFIDENCE = 0.25
IMAGE_SIZE = 640


TARGET_CLASSES = {"korban"}


GRIPPER_OFFSET_X = 0
GRIPPER_OFFSET_Y = 0

# Toleransi dianggap "lurus" (piksel)
TOL_X = 30
TOL_Y = 40


class CameraThread:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise RuntimeError("Webcam tidak dapat dibuka!")
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ret, f = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = f

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        self.cap.release()

# ==================================
# GARIS BANTU
# ==================================
def draw_guides(img, gx, gy):
    h, w = img.shape[:2]
    white = (255, 255, 255)

    # Garis tengah (putus-putus dibuat dari segmen pendek)
    for y in range(0, h, 20):
        cv2.line(img, (gx, y), (gx, min(y + 10, h)), white, 1)
    for x in range(0, w, 20):
        cv2.line(img, (x, gy), (min(x + 10, w), gy), white, 1)

    # Kotak toleransi
    cv2.rectangle(img, (gx - TOL_X, gy - TOL_Y), (gx + TOL_X, gy + TOL_Y),
                  (255, 200, 0), 1)

    # Crosshair di titik gripper
    cv2.circle(img, (gx, gy), 6, (0, 255, 255), 2)
    cv2.line(img, (gx - 15, gy), (gx + 15, gy), (0, 255, 255), 2)
    cv2.line(img, (gx, gy - 15), (gx, gy + 15), (0, 255, 255), 2)


def pick_target(r, names):
    """Pilih objek target dengan confidence tertinggi."""
    best = None
    for box in r.boxes:
        name = names[int(box.cls[0])].lower()
        if name not in TARGET_CLASSES:
            continue
        conf = float(box.conf[0])
        if best is None or conf > best[0]:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            best = (conf, name, x1, y1, x2, y2)
    return best


def draw_alignment(img, target, gx, gy):
    conf, name, x1, y1, x2, y2 = target
    ox, oy = (x1 + x2) // 2, (y1 + y2) // 2
    err_x, err_y = ox - gx, oy - gy

    ok_x = abs(err_x) <= TOL_X
    ok_y = abs(err_y) <= TOL_Y

    if ok_x and ok_y:
        color, status = (0, 255, 0), "LURUS - SIAP"
    elif ok_x or ok_y:
        color, status = (0, 255, 255), "HAMPIR"
    else:
        color, status = (0, 0, 255), "BELUM LURUS"

    # Garis dari gripper ke pusat objek
    cv2.line(img, (gx, gy), (ox, oy), color, 2)
    cv2.circle(img, (ox, oy), 6, color, -1)

    # Instruksi arah (objek di kiri gripper -> robot geser kiri)
    hints = []
    if not ok_x:
        hints.append("GESER KIRI" if err_x < 0 else "GESER KANAN")
    if not ok_y:
        hints.append("MAJU" if err_y < 0 else "MUNDUR")
    hint = " + ".join(hints) if hints else "TAHAN"

    h, w = img.shape[:2]
    size_pct = (y2 - y1) / h * 100

    cv2.rectangle(img, (0, h - 75), (w, h), (0, 0, 0), -1)
    cv2.putText(img, f"{name} {conf:.2f} | {status}", (10, h - 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"Err X: {err_x:+d}px  Err Y: {err_y:+d}px  Tinggi obj: {size_pct:.0f}%",
                (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(img, hint, (10, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# ==================================
# MAIN
# ==================================
model = YOLO(str(MODEL_PATH))
print("Kelas:", model.names)
cam = CameraThread(CAMERA_ID)

while cam.read() is None:
    time.sleep(0.01)
for _ in range(5):
    model.predict(cam.read(), imgsz=IMAGE_SIZE, device=0, verbose=False)

fps_smooth, prev = 0.0, time.time()

while True:
    frame = cam.read()
    if frame is None:
        continue

    r = model.predict(frame, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                      device=0, verbose=False)[0]
    annotated = r.plot()

    h, w = annotated.shape[:2]
    gx = w // 2 + GRIPPER_OFFSET_X
    gy = h // 2 + GRIPPER_OFFSET_Y

    draw_guides(annotated, gx, gy)

    target = pick_target(r, model.names)
    if target is not None:
        draw_alignment(annotated, target, gx, gy)

    now = time.time()
    fps = 1 / max(now - prev, 1e-6)
    prev = now
    fps_smooth = fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * fps
    cv2.putText(annotated, f"FPS: {fps_smooth:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("KRSRI - Alignment", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.stop()
cv2.destroyAllWindows()