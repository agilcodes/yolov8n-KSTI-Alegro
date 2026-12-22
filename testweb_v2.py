
from ultralytics import YOLO
import cv2
import time
import threading
from pathlib import Path

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_ncnn_model"

CAMERA_ID = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CONFIDENCE = 0.25
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.70

TARGET_CLASSES = {"korban"}

GRIPPER_OFFSET_X = 0
GRIPPER_OFFSET_Y = 0

TOL_X = 30
TOL_Y = 40

# Alignment tidak valid jika frame sumber sudah terlalu lama
MAX_ALIGNMENT_AGE = 0.25


# ==========================================
# CAMERA THREAD
# ==========================================

class CameraThread:

    def __init__(self, src):

        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)

        self.cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG")
        )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError("Webcam tidak dapat dibuka!")

        self.frame = None
        self.timestamp = 0
        self.sequence = 0

        self.capture_fps = 0.0
        self.capture_count = 0
        self.fps_timer = time.perf_counter()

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

            if not ret:
                time.sleep(0.005)
                continue

            timestamp = time.perf_counter()

            with self.lock:

                self.frame = frame
                self.timestamp = timestamp
                self.sequence += 1

                self.capture_count += 1

                elapsed = timestamp - self.fps_timer

                if elapsed >= 1.0:

                    self.capture_fps = (
                        self.capture_count / elapsed
                    )

                    self.capture_count = 0
                    self.fps_timer = timestamp

    def read_latest(self):

        with self.lock:

            if self.frame is None:
                return None, 0, 0, 0

            return (
                self.frame.copy(),
                self.timestamp,
                self.sequence,
                self.capture_fps
            )

    def stop(self):

        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


# ==========================================
# INFERENCE THREAD
# ==========================================

class InferenceThread:

    def __init__(self, camera, model):

        self.camera = camera
        self.model = model

        self.running = True
        self.last_sequence = -1

        self.result_lock = threading.Lock()
        self.latest_result = None

        self.detection_fps = 0.0
        self.previous_completion = None

        self.thread = threading.Thread(
            target=self._loop,
            daemon=True
        )

        self.thread.start()

    def _loop(self):

        while self.running:

            frame, timestamp, sequence, camera_fps = (
                self.camera.read_latest()
            )

            if frame is None:
                time.sleep(0.005)
                continue

            # Jangan memproses frame yang sama
            if sequence == self.last_sequence:
                time.sleep(0.001)
                continue

            self.last_sequence = sequence

            # Frame ini menjadi pasangan hasil inferensi
            source_frame = frame

            start = time.perf_counter()

            result = self.model.predict(
                source=source_frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                device="cpu",
                verbose=False
            )[0]

            completed = time.perf_counter()

            predict_ms = (completed - start) * 1000

            # Hitung FPS berdasarkan hasil inferensi selesai
            if self.previous_completion is not None:

                interval = completed - self.previous_completion

                current_fps = 1.0 / max(interval, 0.000001)

                self.detection_fps = (
                    current_fps if self.detection_fps == 0
                    else 0.8 * self.detection_fps
                    + 0.2 * current_fps
                )

            self.previous_completion = completed

            detections = []
            target = None

            for box in result.boxes:

                class_id = int(box.cls[0])
                name = self.model.names[class_id].lower()
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detection = (
                    name,
                    confidence,
                    x1,
                    y1,
                    x2,
                    y2
                )

                detections.append(detection)

                # Pilih Korban dengan confidence tertinggi
                if name in TARGET_CLASSES:

                    if (
                        target is None
                        or confidence > target[1]
                    ):
                        target = detection

            # Simpan frame dan hasil deteksi secara bersamaan
            output = {
                "frame": source_frame,
                "timestamp": timestamp,
                "sequence": sequence,
                "detections": detections,
                "target": target,
                "predict_ms": predict_ms,
                "detection_fps": self.detection_fps,
                "camera_fps": camera_fps,
                "completed": completed
            }

            with self.result_lock:
                self.latest_result = output

    def read_result(self):

        with self.result_lock:

            if self.latest_result is None:
                return None

            return self.latest_result

    def stop(self):

        self.running = False
        self.thread.join(timeout=3)


# ==========================================
# GAMBAR GUIDES
# ==========================================

def draw_guides(img, gx, gy):

    h, w = img.shape[:2]

    white = (255, 255, 255)

    for y in range(0, h, 20):

        cv2.line(
            img,
            (gx, y),
            (gx, min(y + 10, h)),
            white,
            1
        )

    for x in range(0, w, 20):

        cv2.line(
            img,
            (x, gy),
            (min(x + 10, w), gy),
            white,
            1
        )

    cv2.rectangle(
        img,
        (gx - TOL_X, gy - TOL_Y),
        (gx + TOL_X, gy + TOL_Y),
        (255, 200, 0),
        1
    )

    cv2.circle(
        img,
        (gx, gy),
        6,
        (0, 255, 255),
        2
    )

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


# ==========================================
# GAMBAR BOUNDING BOX
# ==========================================

def draw_detections(img, detections, target):

    for detection in detections:

        name, conf, x1, y1, x2, y2 = detection

        is_target = (
            target is not None
            and detection == target
        )

        if is_target:
            color = (0, 255, 0)
            thickness = 2
        else:
            color = (255, 150, 0)
            thickness = 2

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        label = f"{name} {conf:.2f}"

        cv2.putText(
            img,
            label,
            (x1, max(y1 - 7, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )


# ==========================================
# ALIGNMENT
# ==========================================

def draw_alignment(img, target, gx, gy):

    name, conf, x1, y1, x2, y2 = target

    ox = (x1 + x2) // 2
    oy = (y1 + y2) // 2

    err_x = ox - gx
    err_y = oy - gy

    ok_x = abs(err_x) <= TOL_X
    ok_y = abs(err_y) <= TOL_Y

    if ok_x and ok_y:

        color = (0, 255, 0)
        status = "LURUS - SIAP"

    elif ok_x or ok_y:

        color = (0, 255, 255)
        status = "HAMPIR"

    else:

        color = (0, 0, 255)
        status = "BELUM LURUS"

    cv2.line(
        img,
        (gx, gy),
        (ox, oy),
        color,
        2
    )

    cv2.circle(
        img,
        (ox, oy),
        6,
        color,
        -1
    )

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


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("======================================")
    print("KRSRI - YOLOv8 NCNN SYNCHRONIZED")
    print("======================================")

    print("Loading model...")

    model = YOLO(str(MODEL_PATH))

    print("Model loaded!")
    print("Classes:", model.names)

    camera = None
    inference = None

    try:

        camera = CameraThread(CAMERA_ID)

        print("Waiting for camera...")

        frame = None

        while frame is None:

            frame, _, _, _ = camera.read_latest()
            time.sleep(0.005)

        print("Warm-up inference...")

        for _ in range(5):

            model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                device="cpu",
                verbose=False
            )

        print("Starting inference...")

        inference = InferenceThread(camera, model)

        print("System ready. Press Q to exit.")

        last_displayed_sequence = -1

        while True:

            output = inference.read_result()

            if output is None:
                time.sleep(0.005)
                continue

            # Jangan render hasil yang sama berulang kali
            if output["sequence"] == last_displayed_sequence:

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                time.sleep(0.002)
                continue

            last_displayed_sequence = output["sequence"]

            # Gunakan FRAME SUMBER yang sama dengan YOLO
            annotated = output["frame"].copy()

            h, w = annotated.shape[:2]

            gx = w // 2 + GRIPPER_OFFSET_X
            gy = h // 2 + GRIPPER_OFFSET_Y

            draw_guides(annotated, gx, gy)

            detections = output["detections"]
            target = output["target"]

            draw_detections(
                annotated,
                detections,
                target
            )

            # Usia frame sumber saat gambar ditampilkan
            frame_age = (
                time.perf_counter() - output["timestamp"]
            )

            alignment_valid = (
                frame_age <= MAX_ALIGNMENT_AGE
            )

            if target is not None and alignment_valid:

                draw_alignment(
                    annotated,
                    target,
                    gx,
                    gy
                )

            elif target is None:

                cv2.putText(
                    annotated,
                    "TARGET KORBAN TIDAK TERDETEKSI",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

            else:

                cv2.putText(
                    annotated,
                    "ALIGNMENT TIDAK VALID - FRAME LAMA",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

            # Informasi performa
            cv2.putText(
                annotated,
                f"Camera FPS: {output['camera_fps']:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"YOLO FPS: {output['detection_fps']:.1f}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"Predict: {output['predict_ms']:.1f} ms",
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.putText(
                annotated,
                f"Frame age: {frame_age * 1000:.0f} ms",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "KRSRI - YOLOv8 Synchronized",
                annotated
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        if inference is not None:
            inference.stop()

        if camera is not None:
            camera.stop()

        cv2.destroyAllWindows()

        print("Program stopped.")


if __name__ == "__main__":
    main()
