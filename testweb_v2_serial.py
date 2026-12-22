
from ultralytics import YOLO
import cv2
import time
import threading
from pathlib import Path

try:
    import serial
except ImportError:
    serial = None

# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_ncnn_model"

CAMERA_ID = 0

# USB serial ESP32
ESP32_PORT = "/dev/ttyACM0"
ESP32_BAUDRATE = 115200
SERIAL_TIMEOUT = 0.0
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
# KOMUNIKASI SERIAL ESP32
# ==========================================

class ESP32Serial:

    def __init__(self, port, baudrate):
        self.ser = None
        self.last_alignment_command = None

        if serial is None:
            print("[ESP32] PySerial belum terpasang.")
            return

        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=SERIAL_TIMEOUT,
                write_timeout=0.2
            )
            # ESP32 dapat reset ketika port serial dibuka
            time.sleep(2.0)
            self.ser.reset_input_buffer()
            print(f"[ESP32] Terhubung pada {port} ({baudrate} baud)")
        except Exception as e:
            print(f"[ESP32] Gagal membuka serial {port}: {e}")
            self.ser = None

    def connected(self):
        return self.ser is not None and self.ser.is_open

    def send(self, command):
        if not self.connected():
            print(f"[ESP32] Tidak terkoneksi. Perintah diabaikan: {command}")
            return False

        try:
            message = (command.strip() + "\n").encode("utf-8")
            self.ser.write(message)
            self.ser.flush()
            print(f"[RASPI -> ESP32] {command}")
            return True
        except Exception as e:
            print(f"[ESP32] Gagal mengirim perintah: {e}")
            return False

    def send_alignment(self, command):
        # Kirim hanya ketika arah berubah, bukan pada setiap frame.
        if command != self.last_alignment_command:
            if self.send(command):
                self.last_alignment_command = command

    def reset_alignment(self):
        self.last_alignment_command = None

    def read_messages(self):
        if not self.connected():
            return

        try:
            while self.ser.in_waiting:
                line = self.ser.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()
                if line:
                    print(f"[ESP32 -> RASPI] {line}")
        except Exception as e:
            print(f"[ESP32] Gagal membaca serial: {e}")

    def close(self):
        if self.connected():
            self.ser.close()
            print("[ESP32] Serial ditutup.")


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

    return ok_x, ok_y, err_x, err_y


# ==========================================
# MAIN PROGRAM
# ==========================================


def main():

    print("======================================")
    print("KRSRI - YOLOv8 NCNN + ESP32 SERIAL")
    print("======================================")

    print("Loading model...")
    model = YOLO(str(MODEL_PATH))
    print("Model loaded!")
    print("Classes:", model.names)

    camera = None
    inference = None
    esp32 = None

    try:
        # Inisialisasi serial ESP32
        esp32 = ESP32Serial(ESP32_PORT, ESP32_BAUDRATE)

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

        print("System ready.")
        print("Keyboard: [L] LOCK saat alignment valid | [P] PING ESP32 | [Q] EXIT")

        last_displayed_sequence = -1
        alignment_ok_now = False
        alignment_timestamp = 0.0
        last_lock_time = 0.0
        LOCK_COOLDOWN = 3.0

        while True:

            # Baca balasan ESP32 tanpa menghentikan kamera/inferensi
            if esp32 is not None:
                esp32.read_messages()

            output = inference.read_result()
            if output is None:
                time.sleep(0.005)
                continue

            # Jangan render hasil yang sama berulang kali
            if output["sequence"] == last_displayed_sequence:

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key == ord("p"):
                    if esp32 is not None:
                        esp32.send("PING")

                elif key == ord("l"):
                    now = time.perf_counter()
                    alignment_fresh = (
                        alignment_ok_now
                        and (now - alignment_timestamp) <= MAX_ALIGNMENT_AGE
                    )

                    if not alignment_fresh:
                        print("[RASPI] LOCK ditolak: target belum lurus atau frame tidak valid.")
                    elif now - last_lock_time < LOCK_COOLDOWN:
                        print("[RASPI] LOCK ditolak: masih dalam cooldown.")
                    elif esp32 is not None and esp32.send("LOCK"):
                        last_lock_time = now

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

            draw_detections(annotated, detections, target)

            # Usia frame sumber saat gambar ditampilkan
            frame_age = time.perf_counter() - output["timestamp"]
            alignment_valid = frame_age <= MAX_ALIGNMENT_AGE

            alignment_ok_now = False
            alignment_timestamp = 0.0

            if target is not None and alignment_valid:

                ok_x, ok_y, err_x, err_y = draw_alignment(
                    annotated, target, gx, gy
                )

                alignment_ok_now = ok_x and ok_y
                if alignment_ok_now:
                    alignment_timestamp = time.perf_counter()

                # Kirim arah koreksi horizontal hanya saat arahnya berubah
                if esp32 is not None:
                    if err_x < -TOL_X:
                        esp32.send_alignment("ALIGN_L")
                    elif err_x > TOL_X:
                        esp32.send_alignment("ALIGN_R")
                    else:
                        esp32.reset_alignment()

            else:

                # Jangan kirim alignment dari frame lama/tanpa target
                if esp32 is not None:
                    esp32.reset_alignment()

                if target is None:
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

            # Status serial dan petunjuk tombol
            serial_connected = esp32 is not None and esp32.connected()
            serial_status = "ESP32: CONNECTED" if serial_connected else "ESP32: DISCONNECTED"
            status_color = (0, 255, 0) if serial_connected else (0, 0, 255)

            cv2.putText(
                annotated, serial_status, (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2
            )
            cv2.putText(
                annotated, "L: LOCK (aligned) | P: PING | Q: EXIT", (10, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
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

            cv2.imshow("KRSRI - YOLOv8 Synchronized", annotated)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("p"):
                if esp32 is not None:
                    esp32.send("PING")
            elif key == ord("l"):
                now = time.perf_counter()
                alignment_fresh = (
                    alignment_ok_now
                    and (now - alignment_timestamp) <= MAX_ALIGNMENT_AGE
                )

                if not alignment_fresh:
                    print("[RASPI] LOCK ditolak: target belum lurus atau frame tidak valid.")
                elif now - last_lock_time < LOCK_COOLDOWN:
                    print("[RASPI] LOCK ditolak: masih dalam cooldown.")
                elif esp32 is not None and esp32.send("LOCK"):
                    last_lock_time = now

    finally:

        if inference is not None:
            inference.stop()

        if camera is not None:
            camera.stop()

        if esp32 is not None:
            esp32.close()

        cv2.destroyAllWindows()
        print("Program stopped.")


if __name__ == "__main__":
    main()
