
from ultralytics import YOLO
import cv2
import time
import threading
from pathlib import Path

# ==================================
# KONFIGURASI
# ==================================

BASE_DIR = Path(__file__).resolve().parent

# Model NCNN
MODEL_PATH = BASE_DIR / "best_ncnn_model"

CAMERA_ID = 1
CONFIDENCE = 0.25
IMAGE_SIZE = 640

TARGET_CLASSES = {"korban"}

# Posisi titik gripper terhadap pusat kamera
GRIPPER_OFFSET_X = 0
GRIPPER_OFFSET_Y = 0

# Toleransi alignment (piksel)
TOL_X = 30
TOL_Y = 40


# ==================================
# CAMERA THREAD
# ==================================

class CameraThread:

    def __init__(self, src):

        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cap.isOpened():
            raise RuntimeError("Webcam tidak dapat dibuka!")

        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True
        )
        self.thread.start()

    def _loop(self):

        while self.running:

            ret, frame = self.cap.read()

            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):

        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):

        self.running = False
        self.thread.join(timeout=1)
        self.cap.release()


# ==================================
# GARIS BANTU GRIPPER
# ==================================

def draw_guides(img, gx, gy):

    h, w = img.shape[:2]

    white = (255, 255, 255)

    # Garis tengah vertikal
    for y in range(0, h, 20):
        cv2.line(
            img,
            (gx, y),
            (gx, min(y + 10, h)),
            white,
            1
        )

    # Garis tengah horizontal
    for x in range(0, w, 20):
        cv2.line(
            img,
            (x, gy),
            (min(x + 10, w), gy),
            white,
            1
        )

    # Kotak toleransi
    cv2.rectangle(
        img,
        (gx - TOL_X, gy - TOL_Y),
        (gx + TOL_X, gy + TOL_Y),
        (255, 200, 0),
        1
    )

    # Crosshair gripper
    cv2.circle(img, (gx, gy), 6, (0, 255, 255), 2)

    cv2.line(
        img,
        (gx - 15, gy),
        (gx + 15, gy),
        (0, 255, 255),
        2
    )

    cv2.line(
        img,
        (gx, gy - 15),
        (gx, gy + 15),
        (0, 255, 255),
        2
    )


# ==================================
# PILIH TARGET KORBAN
# ==================================

def pick_target(result, names):

    best = None

    for box in result.boxes:

        class_id = int(box.cls[0])
        name = names[class_id].lower()

        if name not in TARGET_CLASSES:
            continue

        conf = float(box.conf[0])

        if best is None or conf > best[0]:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            best = (
                conf,
                name,
                x1,
                y1,
                x2,
                y2
            )

    return best


# ==================================
# ALIGNMENT TARGET
# ==================================

def draw_alignment(img, target, gx, gy):

    conf, name, x1, y1, x2, y2 = target

    # Pusat objek
    ox = (x1 + x2) // 2
    oy = (y1 + y2) // 2

    # Error posisi
    err_x = ox - gx
    err_y = oy - gy

    ok_x = abs(err_x) <= TOL_X
    ok_y = abs(err_y) <= TOL_Y

    # Status alignment
    if ok_x and ok_y:

        color = (0, 255, 0)
        status = "LURUS - SIAP"

    elif ok_x or ok_y:

        color = (0, 255, 255)
        status = "HAMPIR"

    else:

        color = (0, 0, 255)
        status = "BELUM LURUS"

    # Garis gripper menuju pusat objek
    cv2.line(
        img,
        (gx, gy),
        (ox, oy),
        color,
        2
    )

    # Titik pusat objek
    cv2.circle(
        img,
        (ox, oy),
        6,
        color,
        -1
    )

    # Informasi arah
    hints = []

    if not ok_x:
        hints.append(
            "GESER KIRI" if err_x < 0 else "GESER KANAN"
        )

    if not ok_y:
        hints.append(
            "MAJU" if err_y < 0 else "MUNDUR"
        )

    hint = " + ".join(hints) if hints else "TAHAN"

    h, w = img.shape[:2]

    size_pct = (y2 - y1) / h * 100

    # Panel informasi bawah
    cv2.rectangle(
        img,
        (0, h - 75),
        (w, h),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        img,
        f"{name} {conf:.2f} | {status}",
        (10, h - 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    cv2.putText(
        img,
        f"Err X: {err_x:+d}px  Err Y: {err_y:+d}px  Tinggi: {size_pct:.0f}%",
        (10, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    cv2.putText(
        img,
        hint,
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )


# ==================================
# MAIN PROGRAM
# ==================================

def main():

    print("================================")
    print("KRSRI - YOLOv8 NCNN WEBCAM")
    print("================================")

    # Load NCNN model
    print("Loading NCNN model...")

    model = YOLO(str(MODEL_PATH))

    print("Model berhasil dimuat!")
    print("Kelas:", model.names)

    # Inisialisasi webcam
    cam = CameraThread(CAMERA_ID)

    print("Menunggu frame webcam...")

    try:

        while cam.read() is None:
            time.sleep(0.01)

        # Warm-up inference
        print("Melakukan warm-up...")

        for _ in range(5):

            model.predict(
                cam.read(),
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                device="cpu",
                verbose=False
            )

        print("Webcam siap!")
        print("Tekan Q untuk keluar.")

        fps_smooth = 0.0
        prev = time.time()

        while True:

            frame = cam.read()

            if frame is None:
                continue

            # Inference NCNN
            inference_start = time.perf_counter()

            result = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                device="cpu",
                verbose=False
            )[0]

            inference_time = (
                time.perf_counter() - inference_start
            ) * 1000

            # Gambar bounding box
            annotated = result.plot()

            h, w = annotated.shape[:2]

            # Posisi gripper
            gx = w // 2 + GRIPPER_OFFSET_X
            gy = h // 2 + GRIPPER_OFFSET_Y

            # Gambar garis bantu
            draw_guides(annotated, gx, gy)

            # Cari target korban
            target = pick_target(result, model.names)

            if target is not None:

                draw_alignment(
                    annotated,
                    target,
                    gx,
                    gy
                )

            else:

                cv2.putText(
                    annotated,
                    "TARGET KORBAN TIDAK TERDETEKSI",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

            # Hitung FPS aktual loop
            now = time.time()

            fps = 1 / max(now - prev, 1e-6)
            prev = now

            fps_smooth = (
                fps if fps_smooth == 0
                else 0.9 * fps_smooth + 0.1 * fps
            )

            # Informasi performa
            cv2.putText(
                annotated,
                f"FPS: {fps_smooth:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Inference: {inference_time:.1f} ms",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Tampilkan webcam
            cv2.imshow(
                "KRSRI - NCNN Gripper Alignment",
                annotated
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cam.stop()
        cv2.destroyAllWindows()

        print("Program webcam dihentikan.")


if __name__ == "__main__":
    main()
