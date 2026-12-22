#!/usr/bin/env python3
"""
=============================================================================
KRSRI - YOLOv8 NCNN + ESP32 KOMUNIKASI WIFI UDP
Sistem Vision & Kontrol Gripper Robot Hexapod KRSRI
=============================================================================
Menggantikan komunikasi Serial (testweb_v2_serial.py) dengan WiFi UDP.
Mendukung:
- Deteksi target korban real-time dengan YOLOv8 NCNN
- Threading decoupled: Kamera, Inferensi, dan UDP Receiver
- Auto-discovery IP ESP32 via broadcast
- Koreksi arah otomatis (ALIGN_L, ALIGN_R) dengan anti-spam debouncing
- Eksekusi capit/gripper (LOCK, ARM_PREPARE, ARM_RELEASE, ARM_STANDBY)
=============================================================================
"""

import sys
import time
import socket
import threading
import queue
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

# ==========================================
# KONFIGURASI SISTEM & DEFAULT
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

# Alignment tidak valid jika frame sumber sudah terlalu lama (detik)
MAX_ALIGNMENT_AGE = 0.25

# Konfigurasi Jaringan UDP ESP32
DEFAULT_ESP32_IP = "192.168.1.50"   # Ganti sesuai IP ESP32 atau gunakan Auto-Discover
DEFAULT_ESP32_PORT = 4210
UDP_LOCAL_PORT = 0                 # 0 = OS menentukan ephemeral port
UDP_HEARTBEAT_TIMEOUT = 3.5        # Detik tanpa respon = status disconnected
ALIGN_REFRESH_INTERVAL = 0.35      # Refresh interval (detik) untuk alignment yang stabil


# ==========================================
# KOMUNIKASI UDP ESP32
# ==========================================

class ESP32UDP:
    """
    Menangani komunikasi non-blocking UDP antara Raspberry Pi dan ESP32.
    Memiliki receiver thread mandiri agar komunikasi jaringan tidak pernah
    menghambat (lag) frame processing ataupun inferensi YOLO.
    """

    def __init__(self, target_ip=DEFAULT_ESP32_IP, target_port=DEFAULT_ESP32_PORT, local_port=UDP_LOCAL_PORT):
        self.target_ip = target_ip
        self.target_port = int(target_port)
        self.local_port = int(local_port)

        self.last_alignment_command = None
        self.last_alignment_time = 0.0

        self.last_rx_time = 0.0
        self.last_ping_tx_time = 0.0
        self.last_latency_ms = None
        self.robot_status = "UNKNOWN"

        self.rx_queue = queue.Queue(maxsize=100)
        self.running = True

        # Inisialisasi socket UDP
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("", self.local_port))
            self.sock.settimeout(0.2)
            actual_port = self.sock.getsockname()[1]
            print(f"[UDP] Socket siap pada local port {actual_port}, target: {self.target_ip}:{self.target_port}")
        except Exception as e:
            print(f"[UDP] Gagal inisialisasi socket UDP: {e}")
            self.sock = None
            self.running = False
            return

        # Thread penerima pesan di background
        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.rx_thread.start()

    def discover_ip(self, timeout=2.0):
        """Mencari IP ESP32 di jaringan secara otomatis menggunakan broadcast."""
        if not self.sock:
            return False

        print("[UDP] Mencari ESP32 di jaringan via broadcast...")
        broadcast_addr = ("255.255.255.255", self.target_port)
        start_time = time.perf_counter()

        try:
            self.sock.sendto(b"DISCOVER", broadcast_addr)
            self.sock.sendto(b"PING", broadcast_addr)
        except Exception as e:
            print(f"[UDP] Error broadcast discovery: {e}")

        while time.perf_counter() - start_time < timeout:
            if self.is_connected():
                print(f"[UDP] Ditemukan ESP32 pada IP: {self.target_ip}")
                return True
            time.sleep(0.05)

        print("[UDP] Discovery selesai (belum ada respon discovery). Menggunakan target IP yang ada.")
        return False

    def _rx_loop(self):
        """Loop thread background untuk membaca paket masuk dari ESP32."""
        while self.running and self.sock:
            try:
                data, addr = self.sock.recvfrom(512)
                if not data:
                    continue

                msg = data.decode("utf-8", errors="ignore").strip()
                now = time.perf_counter()
                self.last_rx_time = now

                # Update target IP jika paket berasal dari ESP32
                if self.target_ip in ("255.255.255.255", "AUTO", "") or addr[0] == self.target_ip:
                    self.target_ip = addr[0]

                # Update metrik latency jika respon PING
                if msg == "PONG" and self.last_ping_tx_time > 0:
                    self.last_latency_ms = (now - self.last_ping_tx_time) * 1000.0

                # Parsing status robot
                if msg.startswith("STATUS:"):
                    self.robot_status = msg.split(":", 1)[1]
                elif msg == "DONE:VICTIM_LOCKED":
                    self.robot_status = "CARRYING"
                elif msg == "DONE:VICTIM_RELEASED":
                    self.robot_status = "READY"
                elif msg == "DONE:ARM_STANDBY":
                    self.robot_status = "READY"

                # Masukkan ke queue untuk dibaca di main thread
                try:
                    self.rx_queue.put_nowait((now, addr[0], msg))
                except queue.Full:
                    pass

            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    time.sleep(0.02)

    def is_connected(self):
        """Mengecek apakah koneksi UDP masih fresh (heartbeat terakhir)."""
        if self.sock is None:
            return False
        return (time.perf_counter() - self.last_rx_time) < UDP_HEARTBEAT_TIMEOUT

    def send(self, command):
        """Mengirim perintah teks ke ESP32 melalui UDP."""
        if not self.sock or not self.target_ip:
            print(f"[UDP] Gagal kirim, target IP belum siap: {command}")
            return False

        try:
            msg_bytes = (command.strip() + "\n").encode("utf-8")
            self.sock.sendto(msg_bytes, (self.target_ip, self.target_port))

            if command.strip() == "PING":
                self.last_ping_tx_time = time.perf_counter()

            print(f"[RASPI -> ESP32 ({self.target_ip})] {command}")
            return True
        except Exception as e:
            print(f"[UDP] Gagal mengirim paket '{command}': {e}")
            return False

    def send_alignment(self, command):
        """
        Kirim perintah ALIGN hanya saat terjadi perubahan arah
        atau setelah interval refresh terlewati (mengatasi drop packet di Wi-Fi).
        """
        now = time.perf_counter()
        need_send = (command != self.last_alignment_command) or (now - self.last_alignment_time >= ALIGN_REFRESH_INTERVAL)

        if need_send:
            if self.send(command):
                self.last_alignment_command = command
                self.last_alignment_time = now

    def reset_alignment(self):
        """Reset status alignment jika target hilang dari pandangan."""
        self.last_alignment_command = None

    def read_messages(self):
        """Menguras pesan yang telah diterima dan menampilkannya di terminal."""
        while not self.rx_queue.empty():
            try:
                rx_time, sender_ip, line = self.rx_queue.get_nowait()
                print(f"[ESP32 -> RASPI ({sender_ip})] {line}")
            except queue.Empty:
                break

    def close(self):
        """Menutup socket dan mematikan thread receiver."""
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            print("[UDP] Socket ditutup.")


# ==========================================
# CAMERA THREAD (V4L2 MJPG)
# ==========================================

class CameraThread:

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Webcam (ID: {src}) tidak dapat dibuka!")

        self.frame = None
        self.timestamp = 0.0
        self.sequence = 0

        self.capture_fps = 0.0
        self.capture_count = 0
        self.fps_timer = time.perf_counter()

        self.lock = threading.Lock()
        self.running = True

        self.thread = threading.Thread(target=self._loop, daemon=True)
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
                    self.capture_fps = self.capture_count / elapsed
                    self.capture_count = 0
                    self.fps_timer = timestamp

    def read_latest(self):
        with self.lock:
            if self.frame is None:
                return None, 0.0, 0, 0.0
            return (
                self.frame.copy(),
                self.timestamp,
                self.sequence,
                self.capture_fps
            )

    def stop(self):
        self.running = False
        self.thread.join(timeout=2.0)
        self.cap.release()


# ==========================================
# INFERENCE THREAD (YOLOv8 NCNN)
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

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            frame, timestamp, sequence, camera_fps = self.camera.read_latest()

            if frame is None:
                time.sleep(0.005)
                continue

            # Hindari memproses ulang frame yang sama persis
            if sequence == self.last_sequence:
                time.sleep(0.001)
                continue

            self.last_sequence = sequence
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
            predict_ms = (completed - start) * 1000.0

            if self.previous_completion is not None:
                interval = completed - self.previous_completion
                current_fps = 1.0 / max(interval, 0.000001)
                self.detection_fps = (
                    current_fps if self.detection_fps == 0
                    else 0.8 * self.detection_fps + 0.2 * current_fps
                )

            self.previous_completion = completed

            detections = []
            target = None

            for box in result.boxes:
                class_id = int(box.cls[0])
                name = self.model.names[class_id].lower()
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detection = (name, confidence, x1, y1, x2, y2)
                detections.append(detection)

                # Prioritaskan objek korban dengan tingkat keyakinan (confidence) tertinggi
                if name in TARGET_CLASSES:
                    if target is None or confidence > target[1]:
                        target = detection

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
            return self.latest_result

    def stop(self):
        self.running = False
        self.thread.join(timeout=3.0)


# ==========================================
# VISUALISASI GUI & GUIDES
# ==========================================

def draw_guides(img, gx, gy):
    """Menggambar garis bidik tengah (crosshair) dan zona toleransi penjepit."""
    h, w = img.shape[:2]
    white = (255, 255, 255)

    # Garis putus-putus vertikal
    for y in range(0, h, 20):
        cv2.line(img, (gx, y), (gx, min(y + 10, h)), white, 1)

    # Garis putus-putus horizontal
    for x in range(0, w, 20):
        cv2.line(img, (x, gy), (min(x + 10, w), gy), white, 1)

    # Kotak toleransi posisi jepit
    cv2.rectangle(
        img,
        (gx - TOL_X, gy - TOL_Y),
        (gx + TOL_X, gy + TOL_Y),
        (255, 200, 0),
        1
    )

    # Titik pusat
    cv2.circle(img, (gx, gy), 6, (0, 255, 255), 2)
    cv2.line(img, (gx - 15, gy), (gx + 15, gy), (0, 255, 255), 2)
    cv2.line(img, (gx, gy - 15), (gx, gy + 15), (0, 255, 255), 2) 


def draw_detections(img, detections, target):
    """Menggambar bounding box setiap objek dan memberi sorotan hijau pada target utama."""
    for detection in detections:
        name, conf, x1, y1, x2, y2 = detection
        is_target = (target is not None and detection == target)

        color = (0, 255, 0) if is_target else (255, 150, 0)
        thickness = 2

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        label = f"{name} {conf:.2f}"
        cv2.putText(
            img, label, (x1, max(y1 - 7, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )


def draw_alignment(img, target, gx, gy):
    """Menghitung error posisi pixel dan menampilkan panduan manuver."""
    name, conf, x1, y1, x2, y2 = target

    ox = (x1 + x2) // 2
    oy = (y1 + y2) // 2

    err_x = ox - gx
    err_y = oy - gy

    ok_x = abs(err_x) <= TOL_X
    ok_y = abs(err_y) <= TOL_Y

    if ok_x and ok_y:
        color = (0, 255, 0)
        status = "LURUS - SIAP JEPIT"
    elif ok_x or ok_y:
        color = (0, 255, 255)
        status = "HAMPIR LURUS"
    else:
        color = (0, 0, 255)
        status = "BELUM LURUS"

    # Garis vektor dari target ke titik gripper
    cv2.line(img, (gx, gy), (ox, oy), color, 2)
    cv2.circle(img, (ox, oy), 6, color, -1)

    hints = []
    if not ok_x:
        hints.append("GESER KIRI" if err_x < 0 else "GESER KANAN")
    if not ok_y:
        hints.append("MAJU" if err_y < 0 else "MUNDUR")

    hint = " + ".join(hints) if hints else "TAHAN / KUNCI POSISI"

    h, w = img.shape[:2]
    size_pct = (y2 - y1) / h * 100

    # Panel status bawah
    cv2.rectangle(img, (0, h - 75), (w, h), (0, 0, 0), -1)
    cv2.putText(
        img, f"{name.upper()} {conf:.2f} | {status}", (10, h - 52),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )
    cv2.putText(
        img, f"Err X: {err_x:+d}px  Err Y: {err_y:+d}px  Tinggi: {size_pct:.0f}%", (10, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
    )
    cv2.putText(
        img, hint, (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )

    return ok_x, ok_y, err_x, err_y


def draw_hud(img, output, frame_age, esp32):
    """Menampilkan informasi telemetri sistem, kamera, inferensi, dan status UDP."""
    h, w = img.shape[:2]

    # Telemetri Vision (Kiri Atas)
    cv2.putText(
        img, f"Cam FPS: {output['camera_fps']:.1f}", (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
    )
    cv2.putText(
        img, f"YOLO FPS: {output['detection_fps']:.1f}", (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
    )
    cv2.putText(
        img, f"Latency: {output['predict_ms']:.1f}ms (Age: {frame_age*1000:.0f}ms)", (10, 71),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
    )

    # Telemetri ESP32 UDP (Kiri Tengah)
    is_conn = esp32 is not None and esp32.is_connected()
    conn_str = f"UDP: CONNECTED ({esp32.target_ip})" if is_conn else f"UDP: DISCONNECTED ({esp32.target_ip})"
    conn_color = (0, 255, 0) if is_conn else (0, 0, 255)

    cv2.putText(
        img, conn_str, (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, conn_color, 2
    )

    r_status = esp32.robot_status if esp32 else "N/A"
    lat_str = f"{esp32.last_latency_ms:.1f}ms" if (esp32 and esp32.last_latency_ms) else "--"
    cv2.putText(
        img, f"Robot: {r_status} | Ping: {lat_str}", (10, 122),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
    )

    # Hotkey panduan (Kiri Bawah sebelum panel)
    cv2.putText(
        img, "[L] LOCK | [O] PREP | [R] RELEASE | [B] STANDBY | [P] PING | [S] STATUS | [Q] QUIT",
        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1
    )


# ==========================================
# MAIN ROUTINE
# ==========================================

def handle_key_command(key, esp32, alignment_ok_now, alignment_timestamp, last_lock_time, lock_cooldown):
    """Menangani input tombol keyboard OpenCV."""
    now = time.perf_counter()

    if key == ord("q"):
        return False, last_lock_time

    if esp32 is None:
        return True, last_lock_time

    if key == ord("p"):
        esp32.send("PING")

    elif key == ord("s"):
        esp32.send("STATUS")

    elif key == ord("o"):
        print("[RASPI] Menyiapkan lengan (ARM_PREPARE)...")
        esp32.send("ARM_PREPARE")

    elif key == ord("r"):
        print("[RASPI] Meletakkan korban di Safe Zone (ARM_RELEASE)...")
        esp32.send("ARM_RELEASE")

    elif key == ord("b"):
        print("[RASPI] Mengembalikan lengan ke posisi standby (ARM_STANDBY)...")
        esp32.send("ARM_STANDBY")

    elif key == ord("l"):
        alignment_fresh = alignment_ok_now and (now - alignment_timestamp) <= MAX_ALIGNMENT_AGE

        if not alignment_fresh:
            print("[RASPI] LOCK ditolak: target belum lurus atau data frame kedaluwarsa.")
        elif (now - last_lock_time) < lock_cooldown:
            print(f"[RASPI] LOCK ditolak: masih dalam cooldown ({lock_cooldown - (now - last_lock_time):.1f}s).")
        else:
            print("[RASPI] Melakukan LOCK Korban!")
            if esp32.send("LOCK"):
                last_lock_time = now

    return True, last_lock_time


def main():
    parser = argparse.ArgumentParser(description="KRSRI Hexapod Vision + ESP32 WiFi UDP")
    parser.add_argument("--ip", type=str, default=DEFAULT_ESP32_IP, help="IP Address ESP32 (default: 192.168.1.50)")
    parser.add_argument("--port", type=int, default=DEFAULT_ESP32_PORT, help="Port UDP ESP32 (default: 4210)")
    parser.add_argument("--camera", type=int, default=CAMERA_ID, help="Camera device ID (default: 0)")
    parser.add_argument("--no-discover", action="store_true", help="Nonaktifkan auto-discovery broadcast saat start")
    args = parser.parse_args()

    print("=" * 60)
    print("   KRSRI HEXAPOD - YOLOv8 NCNN + ESP32 WIFI UDP")
    print("=" * 60)

    # Inisialisasi UDP ESP32
    esp32 = ESP32UDP(target_ip=args.ip, target_port=args.port)

    if not args.no_discover and (args.ip == DEFAULT_ESP32_IP or args.ip in ("AUTO", "")):
        esp32.discover_ip(timeout=1.5)

    # Kirim PING awal
    esp32.send("PING")
    esp32.send("STATUS")

    print("\nMemuat model YOLO NCNN...")
    model = YOLO(str(MODEL_PATH))
    print(f"Model berhasil dimuat! Kelas yang dikenali: {model.names}")

    camera = None
    inference = None

    try:
        print("Membuka kamera...")
        camera = CameraThread(args.camera)

        # Tunggu frame pertama
        frame = None
        while frame is None:
            frame, _, _, _ = camera.read_latest()
            time.sleep(0.005)

        print("Pemanasan inferensi (warm-up)...")
        for _ in range(3):
            model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                iou=IOU_THRESHOLD,
                device="cpu",
                verbose=False
            )

        print("Menjalankan thread inferensi...")
        inference = InferenceThread(camera, model)

        print("\nSISTEM SIAP!")
        print("Kontrol Keyboard:")
        print("  [L] LOCK (Jepit jika sejajar) | [O] ARM_PREPARE | [R] ARM_RELEASE")
        print("  [B] ARM_STANDBY               | [P] PING        | [S] STATUS")
        print("  [Q] EXIT")
        print("-" * 60)

        last_displayed_sequence = -1
        alignment_ok_now = False
        alignment_timestamp = 0.0
        last_lock_time = 0.0
        LOCK_COOLDOWN = 3.0

        while True:
            # Baca semua respon masuk dari ESP32
            if esp32 is not None:
                esp32.read_messages()

            output = inference.read_result()
            if output is None:
                time.sleep(0.005)
                continue

            # Jika frame inferensi belum berganti, cukup poll keyboard
            if output["sequence"] == last_displayed_sequence:
                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    keep_running, last_lock_time = handle_key_command(
                        key, esp32, alignment_ok_now, alignment_timestamp, last_lock_time, LOCK_COOLDOWN
                    )
                    if not keep_running:
                        break
                time.sleep(0.002)
                continue

            last_displayed_sequence = output["sequence"]

            # Salin frame untuk anotasi visual
            annotated = output["frame"].copy()
            h, w = annotated.shape[:2]

            gx = w // 2 + GRIPPER_OFFSET_X
            gy = h // 2 + GRIPPER_OFFSET_Y

            draw_guides(annotated, gx, gy)

            detections = output["detections"]
            target = output["target"]

            draw_detections(annotated, detections, target)

            # Hitung usia frame saat ini
            frame_age = time.perf_counter() - output["timestamp"]
            alignment_valid = frame_age <= MAX_ALIGNMENT_AGE

            alignment_ok_now = False
            alignment_timestamp = 0.0

            if target is not None and alignment_valid:
                ok_x, ok_y, err_x, err_y = draw_alignment(annotated, target, gx, gy)

                alignment_ok_now = ok_x and ok_y
                if alignment_ok_now:
                    alignment_timestamp = time.perf_counter()

                # Kirim perintah koreksi arah ALIGN_L / ALIGN_R via UDP
                if esp32 is not None:
                    if err_x < -TOL_X:
                        esp32.send_alignment("ALIGN_L")
                    elif err_x > TOL_X:
                        esp32.send_alignment("ALIGN_R")
                    else:
                        esp32.reset_alignment()

            else:
                # Reset alignment jika target hilang atau frame tidak valid
                if esp32 is not None:
                    esp32.reset_alignment()

                status_msg = "TARGET KORBAN TIDAK TERDETEKSI" if target is None else "FRAME EXPIRED (LATENCY TINGGI)"
                cv2.putText(
                    annotated, status_msg, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
                )

            # Gambar Head-Up Display (HUD)
            draw_hud(annotated, output, frame_age, esp32)

            cv2.imshow("KRSRI - YOLOv8 UDP Synchronized", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                keep_running, last_lock_time = handle_key_command(
                    key, esp32, alignment_ok_now, alignment_timestamp, last_lock_time, LOCK_COOLDOWN
                )
                if not keep_running:
                    break

    finally:
        print("\nMenutup sistem...")
        if inference is not None:
            inference.stop()
        if camera is not None:
            camera.stop()
        if esp32 is not None:
            esp32.close()
        cv2.destroyAllWindows()
        print("Sistem berhenti dengan aman.")


if __name__ == "__main__":
    main()
