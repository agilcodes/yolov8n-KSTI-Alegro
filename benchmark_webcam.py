
from ultralytics import YOLO

import cv2
import time
import threading

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_ncnn_model"

CAMERA_ID = 0

IMAGE_SIZE = 640
CONFIDENCE = 0.25

MODE = 2
# 0 = Camera only
# 1 = Camera + YOLO tanpa visualisasi
# 2 = Camera + YOLO dengan visualisasi


class Camera:

    def __init__(self):

        self.cap = cv2.VideoCapture(
            CAMERA_ID,
            cv2.CAP_V4L2
        )

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError("Kamera gagal dibuka")

        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(
            target=self.update,
            daemon=True
        )

        self.thread.start()

    def update(self):

        while self.running:

            ret, frame = self.cap.read()

            if ret:

                with self.lock:
                    self.frame = frame

    def read(self):

        with self.lock:

            if self.frame is None:
                return None

            return self.frame.copy()

    def stop(self):

        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


def main():

    print("Benchmark mode:", MODE)

    model = None

    if MODE in (1, 2):

        print("Loading NCNN model...")

        model = YOLO(str(MODEL_PATH))

    cam = Camera()

    # Warm-up
    if model is not None:

        while True:

            frame = cam.read()

            if frame is not None:
                break

            time.sleep(0.01)

        for _ in range(5):

            model.predict(
                frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                device="cpu",
                verbose=False
            )

    count = 0

    start = time.perf_counter()
    last = start

    fps = 0.0
    inference_ms = 0.0

    print("Benchmark berjalan. Tekan Q untuk berhenti.")

    try:

        while True:

            loop_start = time.perf_counter()

            frame = cam.read()

            if frame is None:
                continue

            if model is not None:

                inference_start = time.perf_counter()

                result = model.predict(
                    frame,
                    imgsz=IMAGE_SIZE,
                    conf=CONFIDENCE,
                    device="cpu",
                    verbose=False
                )[0]

                inference_ms = (
                    time.perf_counter() - inference_start
                ) * 1000

                if MODE == 2:

                    output = result.plot()

                    cv2.putText(
                        output,
                        f"FPS: {fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.imshow(
                        "YOLO Benchmark",
                        output
                    )

            else:

                cv2.imshow(
                    "Camera Benchmark",
                    frame
                )

            count += 1

            now = time.perf_counter()

            if now - last >= 1.0:

                fps = count / (now - last)

                print(
                    f"FPS: {fps:.2f} | "
                    f"Predict: {inference_ms:.2f} ms"
                )

                count = 0
                last = now

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        elapsed = time.perf_counter() - start

        print("\nBenchmark selesai.")
        print(f"Durasi: {elapsed:.2f} detik")

        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
