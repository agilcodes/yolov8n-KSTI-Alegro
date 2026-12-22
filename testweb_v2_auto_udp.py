#!/usr/bin/env python3
"""
=============================================================================
KRSRI HEXAPOD - FULL AUTONOMOUS VISION & UDP CONTROL (YOLOv8 + ESP32)
=============================================================================
Fitur Utama:
1. FULL AUTONOMOUS: Berjalan otomatis tanpa butuh input keyboard/mouse.
2. AUTO-ALIGNMENT: Mengirim koreksi ALIGN_L / ALIGN_R via UDP secara adaptif.
3. AUTO-LOCK FSM: Begitu target korban lurus & stabil di kotak toleransi,
   langsung mengirim perintah LOCK ke ESP32 secara otomatis.
4. HEADLESS & GUI READY: Otomatis mendeteksi jika tidak ada layar monitor
   (misal saat lomba via background service) tanpa crash.
5. AUTO-DISCOVERY UDP: Mencari IP ESP32 otomatis via broadcast UDP.
6. PROTOKOL UDP TANGGUH: Threaded non-blocking receiver, anti-flood debouncing,
   dan heartbeat/status tracking.
=============================================================================
"""

import sys
import os
import time
import socket
import threading
import queue
import argparse
from pathlib import Path

import cv2

# ==========================================
# KONFIGURASI DEFAULT & TUNING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Daftar prioritas model yang akan dicari
MODEL_CANDIDATES = [
    BASE_DIR / "best_ncnn_model",
    BASE_DIR / "runs" / "KRSRI_YOLOv8n-2" / "weights" / "best.pt",
    BASE_DIR / "runs" / "KRSRI_YOLOv8n" / "weights" / "best.pt",
    BASE_DIR / "best.pt",
    BASE_DIR / "yolov8n.pt"
]

CAMERA_ID = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.70

TARGET_CLASSES = {"korban"}

# Offset fisik titik jepit capit terhadap tengah frame kamera (pixel)
GRIPPER_OFFSET_X = 0
GRIPPER_OFFSET_Y = 0

# Toleransi error posisi (pixel) agar korban dinyatakan LURUS / CENTERED
TOL_X = 30
TOL_Y = 40

# Batas usia frame (detik); jika inferensi lag melebihi ini, alignment dibatalkan
MAX_FRAME_AGE = 0.25

# Waktu kestabilan posisi (detik / jumlah frame) sebelum otomatis LOCK
REQUIRED_STABLE_FRAMES = 5       # Minimal 5 frame berturut-turut posisi lurus
REQUIRED_STABLE_TIME = 0.35       # Minimal 0.35 detik posisi stabil lurus
LOCK_COOLDOWN = 4.0               # Jeda penguncian (detik)

# Konfigurasi Jaringan UDP
DEFAULT_ESP32_IP = "192.168.1.50"
DEFAULT_ESP32_PORT = 4210
UDP_LOCAL_PORT = 0
UDP_TIMEOUT_SEC = 3.5
ALIGN_SEND_INTERVAL = 0.30        # Refresh rate pengiriman ALIGN yang sama (detik)


# ==========================================
# STATUS FSM (FINITE STATE MACHINE) OTOMATIS
# ==========================================

class AutonomousState:
    SEARCHING     = "SEARCHING"       # Mencari target korban di arena
    ALIGNING      = "ALIGNING"        # Target terlihat, menyesuaikan arah (L/R)
    LOCK_VERIFY   = "LOCK_VERIFY"     # Target di tengah, memverifikasi stabilitas
    TRIGGER_LOCK  = "TRIGGER_LOCK"    # Menembakkan perintah LOCK ke ESP32
    EXECUTING     = "EXECUTING"       # ESP32 sedang proses jepit & angkat
    CARRYING      = "CARRYING"        # Korban sudah terangkat di capit robot


# ==========================================
# KOMUNIKASI UDP NON-BLOCKING DENGAN THREAD
# ==========================================

class ESP32UDPClient:
    """
    Klien UDP asinkron untuk komunikasi berkecepatan tinggi dengan ESP32.
    Memiliki receiver thread mandiri agar inferensi YOLO tidak pernah terhambat.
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

        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("", self.local_port))
            self.sock.settimeout(0.2)
            actual_port = self.sock.getsockname()[1]
            print(f"[UDP] Socket terikat pada local port {actual_port}. Target: {self.target_ip}:{self.target_port}")
        except Exception as e:
            print(f"[UDP] Gagal membuat socket UDP: {e}")
            self.sock = None
            self.running = False
            return

        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.rx_thread.start()

    def discover_ip(self, timeout=2.0):
        """Mencari ESP32 di jaringan secara otomatis via broadcast."""
        if not self.sock:
            return False

        print("[UDP] Memulai auto-discovery broadcast ke port 4210...")
        broadcast_addr = ("255.255.255.255", self.target_port)
        start_time = time.perf_counter()

        try:
            self.sock.sendto(b"DISCOVER", broadcast_addr)
            self.sock.sendto(b"PING", broadcast_addr)
        except Exception as e:
            print(f"[UDP] Gagal broadcast: {e}")

        while time.perf_counter() - start_time < timeout:
            if self.is_connected():
                print(f"[UDP] Sukses terhubung ke ESP32 pada IP: {self.target_ip}")
                return True
            time.sleep(0.05)

        print(f"[UDP] Auto-discovery timeout. Menggunakan target default: {self.target_ip}")
        return False

    def _rx_loop(self):
        """Menerima respon dari ESP32 di background thread."""
        while self.running and self.sock:
            try:
                data, addr = self.sock.recvfrom(512)
                if not data:
                    continue

                msg = data.decode("utf-8", errors="ignore").strip()
                now = time.perf_counter()
                self.last_rx_time = now

                # Kunci IP pengirim jika sebelumnya belum diketahui
                if self.target_ip in ("255.255.255.255", "AUTO", "") or addr[0] == self.target_ip:
                    self.target_ip = addr[0]

                if msg == "PONG" and self.last_ping_tx_time > 0:
                    self.last_latency_ms = (now - self.last_ping_tx_time) * 1000.0

                if msg.startswith("STATUS:"):
                    self.robot_status = msg.split(":", 1)[1]
                elif msg == "DONE:VICTIM_LOCKED":
                    self.robot_status = "CARRYING"
                elif msg in ("DONE:VICTIM_RELEASED", "DONE:ARM_STANDBY", "DONE:RESET"):
                    self.robot_status = "READY"

                try:
                    self.rx_queue.put_nowait((now, addr[0], msg))
                except queue.Full:
                    pass

            except socket.timeout:
                continue
            except Exception:
                if self.running:
                    time.sleep(0.02)

    def is_connected(self):
        """Memeriksa apakah detak sinyal (heartbeat) ESP32 masih aktif."""
        if self.sock is None:
            return False
        return (time.perf_counter() - self.last_rx_time) < UDP_TIMEOUT_SEC

    def send(self, command):
        """Kirim perintah teks ke ESP32."""
        if not self.sock or not self.target_ip:
            return False

        try:
            msg_bytes = (command.strip() + "\n").encode("utf-8")
            self.sock.sendto(msg_bytes, (self.target_ip, self.target_port))

            if command.strip() == "PING":
                self.last_ping_tx_time = time.perf_counter()

            print(f"[RASPI -> ESP32 ({self.target_ip})] {command}")
            return True
        except Exception as e:
            print(f"[UDP] Gagal mengirim '{command}': {e}")
            return False

    def send_alignment(self, command):
        """
        Kirim perintah ALIGN hanya saat arah berubah atau setelah durasi interval
        agar menghemat bandwidth Wi-Fi namun tetap tahan terhadap packet drop.
        """
        now = time.perf_counter()
        need_send = (command != self.last_alignment_command) or (now - self.last_alignment_time >= ALIGN_SEND_INTERVAL)

        if need_send:
            if self.send(command):
                self.last_alignment_command = command
                self.last_alignment_time = now

    def reset_alignment(self):
        self.last_alignment_command = None

    def drain_messages(self):
        """Mengambil pesan masuk dari queue."""
        messages = []
        while not self.rx_queue.empty():
            try:
                rx_time, sender_ip, line = self.rx_queue.get_nowait()
                messages.append(line)
                print(f"[ESP32 -> RASPI ({sender_ip})] {line}")
            except queue.Empty:
                break
        return messages

    def close(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            print("[UDP] Koneksi UDP ditutup.")


# ==========================================
# THREAD CAPTURE KAMERA (V4L2 MJPG)
# ==========================================

class CameraThread:

    def __init__(self, src, width=CAMERA_WIDTH, height=CAMERA_HEIGHT):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Gagal membuka kamera ID {src}!")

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
            return self.frame.copy(), self.timestamp, self.sequence, self.capture_fps

    def stop(self):
        self.running = False
        self.thread.join(timeout=2.0)
        self.cap.release()


# ==========================================
# THREAD INFERENSI YOLOV8 NCNN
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

            if sequence == self.last_sequence:
                time.sleep(0.001)
                continue

            self.last_sequence = sequence
            source_frame = frame

            start = time.perf_counter()
            result = self.model.predict(
                source=source_frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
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
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                item = (name, conf, x1, y1, x2, y2)
                detections.append(item)

                if name in TARGET_CLASSES:
                    if target is None or conf > target[1]:
                        target = item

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
# VISUALISASI GUI & HUD (JIKA ADA LAYAR)
# ==========================================

def draw_visuals(img, output, frame_age, esp32, fsm_state, stable_progress):
    h, w = img.shape[:2]
    gx = w // 2 + GRIPPER_OFFSET_X
    gy = h // 2 + GRIPPER_OFFSET_Y

    # Garis Bidik Tengah & Kotak Toleransi
    white = (255, 255, 255)
    for y in range(0, h, 20):
        cv2.line(img, (gx, y), (gx, min(y + 10, h)), white, 1)
    for x in range(0, w, 20):
        cv2.line(img, (x, gy), (min(x + 10, w), gy), white, 1)

    cv2.rectangle(img, (gx - TOL_X, gy - TOL_Y), (gx + TOL_X, gy + TOL_Y), (255, 200, 0), 1)
    cv2.circle(img, (gx, gy), 6, (0, 255, 255), 2)

    # Deteksi Bounding Box
    detections = output["detections"]
    target = output["target"]
    for det in detections:
        name, conf, x1, y1, x2, y2 = det
        is_target = (target is not None and det == target)
        color = (0, 255, 0) if is_target else (255, 150, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{name} {conf:.2f}", (x1, max(y1 - 7, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Status Alignment
    if target is not None:
        name, conf, x1, y1, x2, y2 = target
        ox = (x1 + x2) // 2
        oy = (y1 + y2) // 2
        err_x = ox - gx
        err_y = oy - gy

        ok_x = abs(err_x) <= TOL_X
        ok_y = abs(err_y) <= TOL_Y

        line_color = (0, 255, 0) if (ok_x and ok_y) else (0, 255, 255) if (ok_x or ok_y) else (0, 0, 255)
        cv2.line(img, (gx, gy), (ox, oy), line_color, 2)
        cv2.circle(img, (ox, oy), 6, line_color, -1)

    # Panel Bawah Status FSM
    cv2.rectangle(img, (0, h - 80), (w, h), (0, 0, 0), -1)

    fsm_color = (0, 255, 0) if fsm_state == AutonomousState.CARRYING else \
                (0, 255, 255) if fsm_state == AutonomousState.LOCK_VERIFY else \
                (255, 150, 0) if fsm_state == AutonomousState.ALIGNING else (200, 200, 200)

    cv2.putText(img, f"STATE: {fsm_state} | Stabil: {stable_progress*100:.0f}%", (10, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, fsm_color, 2)

    if target is not None:
        cv2.putText(img, f"Err X: {ox - gx:+d}px  Err Y: {oy - gy:+d}px  Target: {target[0]} ({target[1]:.2f})",
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    else:
        cv2.putText(img, "MENCARI KORBAN... (AUTO SCAN AKTIF)", (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 180, 255), 1)

    # HUD Kiri Atas
    is_conn = esp32.is_connected()
    conn_str = f"UDP: CONNECTED ({esp32.target_ip})" if is_conn else "UDP: WAITING / DISCONNECTED"
    conn_color = (0, 255, 0) if is_conn else (0, 0, 255)

    cv2.putText(img, f"Cam FPS: {output['camera_fps']:.1f} | YOLO FPS: {output['detection_fps']:.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(img, conn_str, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, conn_color, 2)
    cv2.putText(img, f"Robot: {esp32.robot_status} | Ping: {esp32.last_latency_ms or 0:.1f}ms",
                (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)


# ==========================================
# LOOP UTAMA OTOMATIS (AUTONOMOUS ENGINE)
# ==========================================

def find_best_model():
    for candidate in MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return MODEL_CANDIDATES[0]


def main():
    parser = argparse.ArgumentParser(description="KRSRI Hexapod Autonomous Vision + ESP32 UDP")
    parser.add_argument("--ip", type=str, default=DEFAULT_ESP32_IP, help="Target IP ESP32")
    parser.add_argument("--port", type=int, default=DEFAULT_ESP32_PORT, help="Port UDP ESP32")
    parser.add_argument("--camera", type=int, default=CAMERA_ID, help="Camera Index")
    parser.add_argument("--model", type=str, default=None, help="Path ke model YOLO")
    parser.add_argument("--headless", action="store_true", help="Paksa mode tanpa GUI display")
    parser.add_argument("--no-discover", action="store_true", help="Nonaktifkan auto-discovery")
    args = parser.parse_args()

    # Cek apakah GUI display tersedia (misal di Linux/X11)
    has_display = ("DISPLAY" in os.environ or os.name == "nt") and not args.headless

    print("=" * 65)
    print("   KRSRI HEXAPOD - FULL AUTONOMOUS VISION & UDP CONTROL")
    print("=" * 65)

    # 1. Inisialisasi UDP
    esp32 = ESP32UDPClient(target_ip=args.ip, target_port=args.port)
    if not args.no_discover and (args.ip == DEFAULT_ESP32_IP or args.ip in ("AUTO", "")):
        esp32.discover_ip(timeout=1.5)

    esp32.send("PING")
    esp32.send("STATUS")

    # 2. Inisialisasi Model YOLO
    model_path = Path(args.model) if args.model else find_best_model()
    print(f"[YOLO] Memuat model dari: {model_path}")
    if not model_path.exists():
        print(f"[ERROR] File model tidak ditemukan di: {model_path}")
        return

    from ultralytics import YOLO
    model = YOLO(str(model_path))
    print(f"[YOLO] Model siap! Kelas: {model.names}")

    # 3. Inisialisasi Kamera & Inferensi Thread
    camera = None
    inference = None

    try:
        camera = CameraThread(args.camera)
        frame = None
        while frame is None:
            frame, _, _, _ = camera.read_latest()
            time.sleep(0.005)

        # Warm-up model
        for _ in range(3):
            model.predict(source=frame, imgsz=IMAGE_SIZE, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, device="cpu", verbose=False)

        inference = InferenceThread(camera, model)

        print("\n[SYSTEM] SISTEM OTONOM DIMULAI. TIDAK MEMERLUKAN INPUT KEYBOARD.")
        print("[SYSTEM] Robot akan otomatis menyesuaikan arah (ALIGN) dan mengunci (LOCK) korban.")
        print("-" * 65)

        # Variabel State Machine Otomatis
        fsm_state = AutonomousState.SEARCHING
        consecutive_aligned_frames = 0
        first_aligned_time = 0.0
        last_lock_trigger_time = 0.0
        last_displayed_seq = -1
        last_heartbeat_time = time.perf_counter()

        while True:
            # 1. Drain semua balasan dari ESP32
            rx_messages = esp32.drain_messages()
            for msg in rx_messages:
                if msg == "DONE:VICTIM_LOCKED":
                    print("[FSM] >> Konfirmasi diterima: KORBAN BERHASIL TERKUNCI!")
                    fsm_state = AutonomousState.CARRYING
                elif msg in ("DONE:VICTIM_RELEASED", "DONE:ARM_STANDBY", "DONE:RESET"):
                    print("[FSM] >> Korban telah dilepas / Status kembali READY.")
                    fsm_state = AutonomousState.SEARCHING

            # Heartbeat periodik setiap 2.5 detik
            now = time.perf_counter()
            if now - last_heartbeat_time >= 2.5:
                esp32.send("PING")
                esp32.send("STATUS")
                last_heartbeat_time = now

            output = inference.read_result()
            if output is None:
                time.sleep(0.005)
                continue

            if output["sequence"] == last_displayed_seq:
                time.sleep(0.002)
                continue

            last_displayed_seq = output["sequence"]
            frame_age = now - output["timestamp"]
            is_frame_fresh = (frame_age <= MAX_FRAME_AGE)

            target = output["target"]
            stable_progress = 0.0

            # ==========================================
            # LOGIKA UTAMA FINITE STATE MACHINE (FSM)
            # ==========================================

            if fsm_state == AutonomousState.CARRYING:
                # Robot sedang membawa korban; jangan mengunci ulang
                pass

            elif fsm_state == AutonomousState.EXECUTING:
                # Sedang menunggu gerakan capit selesai
                # Proteksi timeout 7 detik jika paket DONE hilang
                if now - last_lock_trigger_time > 7.0:
                    print("[FSM] Timeout menunggu kuncian selesai. Memeriksa status robot...")
                    esp32.send("STATUS")
                    fsm_state = AutonomousState.SEARCHING

            else:
                # Mode Deteksi & Penyelarasan
                if target is not None and is_frame_fresh:
                    name, conf, x1, y1, x2, y2 = target
                    h, w = output["frame"].shape[:2]
                    gx = w // 2 + GRIPPER_OFFSET_X
                    gy = h // 2 + GRIPPER_OFFSET_Y

                    ox = (x1 + x2) // 2
                    oy = (y1 + y2) // 2

                    err_x = ox - gx
                    err_y = oy - gy

                    ok_x = abs(err_x) <= TOL_X
                    ok_y = abs(err_y) <= TOL_Y

                    if not ok_x:
                        # Koreksi arah horizontal
                        consecutive_aligned_frames = 0
                        first_aligned_time = 0.0
                        fsm_state = AutonomousState.ALIGNING

                        if err_x < -TOL_X:
                            esp32.send_alignment("ALIGN_L")
                        elif err_x > TOL_X:
                            esp32.send_alignment("ALIGN_R")

                    else:
                        # Objek sudah di dalam batas horizontal
                        if first_aligned_time == 0.0:
                            first_aligned_time = now
                        consecutive_aligned_frames += 1

                        aligned_duration = now - first_aligned_time
                        stable_progress = min(1.0, max(consecutive_aligned_frames / REQUIRED_STABLE_FRAMES,
                                                       aligned_duration / REQUIRED_STABLE_TIME))

                        fsm_state = AutonomousState.LOCK_VERIFY

                        # Pastikan kestabilan terpenuhi
                        is_stable = (consecutive_aligned_frames >= REQUIRED_STABLE_FRAMES and
                                     aligned_duration >= REQUIRED_STABLE_TIME)

                        if is_stable and (now - last_lock_trigger_time >= LOCK_COOLDOWN):
                            # Jika robot belum membawa korban dan tidak sibuk
                            if esp32.robot_status != "BUSY" and esp32.robot_status != "CARRYING":
                                print(f"\n[FSM] >>> TARGET KORBAN TERKUNCI SECARA PRESISI! EKSEKUSI LOCK OTOMATIS! <<<")
                                esp32.send("ALIGN_OK")
                                time.sleep(0.05)
                                esp32.send("LOCK")

                                last_lock_trigger_time = now
                                fsm_state = AutonomousState.EXECUTING
                                consecutive_aligned_frames = 0
                                first_aligned_time = 0.0

                else:
                    # Tidak ada korban dalam pandangan
                    consecutive_aligned_frames = 0
                    first_aligned_time = 0.0
                    if fsm_state != AutonomousState.EXECUTING:
                        fsm_state = AutonomousState.SEARCHING
                        esp32.reset_alignment()

            # ==========================================
            # RENDER DISPLAY / GUI (JIKA ADA LAYAR)
            # ==========================================
            if has_display:
                annotated = output["frame"].copy()
                draw_visuals(annotated, output, frame_age, esp32, fsm_state, stable_progress)
                cv2.imshow("KRSRI Hexapod - Autonomous UDP Vision", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("[SYSTEM] Dihentikan oleh pengguna (Q).")
                    break
                elif key == ord("r"):
                    # Manual reset state jika diperlukan
                    print("[SYSTEM] Mengirim perintah pelepasan korban...")
                    esp32.send("ARM_RELEASE")

    finally:
        print("\n[SYSTEM] Mematikan sistem...")
        if inference:
            inference.stop()
        if camera:
            camera.stop()
        if esp32:
            esp32.close()
        cv2.destroyAllWindows()
        print("[SYSTEM] Selesai.")


if __name__ == "__main__":
    main()
