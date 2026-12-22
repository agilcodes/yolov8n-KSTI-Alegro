

import socket
import time
import threading
import sys

# ================= KONFIGURASI =================
ESP32_IP = "192.168.1.50"   # Ganti dengan IP ESP32 Anda, atau gunakan auto-discovery
UDP_PORT = 4210            # Port UDP sesuai di ESP32
LOCAL_PORT = 0             # 0 = OS memilih port acak yang tersedia
TIMEOUT = 2.0              # Timeout penerimaan balasan (detik)

class ESP32UdpTester:
    def __init__(self, target_ip, target_port):
        self.target_ip = target_ip
        self.target_port = target_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(("", LOCAL_PORT))
        self.sock.settimeout(TIMEOUT)
        self.running = True

    def discover(self):
        """Mencari ESP32 di jaringan lokal melalui broadcast."""
        print("[DISCOVERY] Mencari ESP32 di jaringan...")
        broadcast_ip = "255.255.255.255"
        try:
            self.sock.sendto(b"DISCOVER", (broadcast_ip, self.target_port))
            self.sock.sendto(b"PING", (broadcast_ip, self.target_port))
            start = time.time()
            while time.time() - start < 3.0:
                try:
                    data, addr = self.sock.recvfrom(1024)
                    msg = data.decode(errors="ignore").strip()
                    print(f"[DISCOVERY] Ditemukan respon dari {addr[0]}:{addr[1]} -> '{msg}'")
                    self.target_ip = addr[0]
                    return self.target_ip
                except socket.timeout:
                    break
        except Exception as e:
            print(f"[DISCOVERY] Error saat discovery: {e}")
        return None

    def send_command(self, cmd, wait_ack=True):
        """Kirim command ke ESP32 dan tunggu balasannya."""
        if not self.target_ip:
            print("[ERROR] Target IP belum ditentukan!")
            return None

        try:
            payload = cmd.strip().encode("utf-8")
            start_t = time.perf_counter()
            self.sock.sendto(payload, (self.target_ip, self.target_port))
            print(f"TX -> [{self.target_ip}:{self.target_port}] : {cmd}")

            if not wait_ack:
                return True

            # Tunggu balasan
            responses = []
            while True:
                try:
                    data, addr = self.sock.recvfrom(1024)
                    elapsed_ms = (time.perf_counter() - start_t) * 1000
                    resp_str = data.decode(errors="ignore").strip()
                    print(f"RX <- [{addr[0]}] ({elapsed_ms:.1f}ms): {resp_str}")
                    responses.append(resp_str)

                    # Jika perintah LOCK atau ARM_RELEASE, ESP32 mengirim ACK dulu lalu DONE nanti
                    if (cmd.upper() in ["LOCK", "ARM_RELEASE"] and 
                        any(r.startswith("ACK:") for r in responses) and 
                        not any(r.startswith("DONE:") or r.startswith("ERR:") for r in responses)):
                        # Set timeout lebih panjang saat gripper bergerak
                        self.sock.settimeout(4.0)
                        continue
                    break
                except socket.timeout:
                    if not responses:
                        print(f"[TIMEOUT] Tidak ada balasan dari ESP32 ({self.target_ip}:{self.target_port})")
                    break
                finally:
                    self.sock.settimeout(TIMEOUT)

            return responses

        except Exception as e:
            print(f"[ERROR] Gagal mengirim: {e}")
            return None

    def close(self):
        self.sock.close()


def run_interactive(tester):
    print("=" * 55)
    print("  ESP32 UDP GRIPPER TEST TOOL (KRSRI HEXAPOD)")
    print("=" * 55)
    print(f"Target IP: {tester.target_ip} | Port: {tester.target_port}")
    print("Pilihan Menu:")
    print("  1. PING             (Uji koneksi & cek RTT / latency)")
    print("  2. STATUS           (Cek status robot: READY/BUSY/CARRYING)")
    print("  3. ALIGN_L          (Test sinyal lurus kiri)")
    print("  4. ALIGN_R          (Test sinyal lurus kanan)")
    print("  5. ARM_PREPARE      (Buka capit & turunkan lengan siap jepit)")
    print("  6. LOCK             (Jepit korban & angkat ke atas)")
    print("  7. ARM_RELEASE      (Turunkan & lepas korban di Safe Zone)")
    print("  8. ARM_STANDBY      (Tutup capit & angkat ke atas standby)")
    print("  D. AUTO DISCOVER    (Cari IP ESP32 otomatis via broadcast)")
    print("  C. UBAH IP          (Ganti target IP ESP32 secara manual)")
    print("  0. KELUAR")
    print("=" * 55)

    while True:
        try:
            pilihan = input("\nMasukkan pilihan [0-8, D, C]: ").strip().upper()
            if pilihan == "0" or pilihan == "Q":
                print("Keluar...")
                break
            elif pilihan == "1":
                tester.send_command("PING")
            elif pilihan == "2":
                tester.send_command("STATUS")
            elif pilihan == "3":
                tester.send_command("ALIGN_L")
            elif pilihan == "4":
                tester.send_command("ALIGN_R")
            elif pilihan == "5":
                tester.send_command("ARM_PREPARE")
            elif pilihan == "6":
                print(">> Menjalankan LOCK (Jepit + Angkat)...")
                tester.send_command("LOCK")
            elif pilihan == "7":
                print(">> Menjalankan ARM_RELEASE (Letakkan di SZ)...")
                tester.send_command("ARM_RELEASE")
            elif pilihan == "8":
                tester.send_command("ARM_STANDBY")
            elif pilihan == "D":
                found_ip = tester.discover()
                if found_ip:
                    print(f"Sukses! IP ESP32 diatur ke: {found_ip}")
                else:
                    print("Gagal menemukan ESP32. Pastikan WiFi sudah tersambung.")
            elif pilihan == "C":
                new_ip = input("Masukkan IP ESP32 baru: ").strip()
                if new_ip:
                    tester.target_ip = new_ip
                    print(f"IP target diperbarui: {tester.target_ip}")
            else:
                # Custom command
                tester.send_command(pilihan)
        except KeyboardInterrupt:
            print("\nDihentikan pengguna.")
            break


def main():
    target_ip = ESP32_IP
    if len(sys.argv) > 1:
        target_ip = sys.argv[1]

    tester = ESP32UdpTester(target_ip, UDP_PORT)

    # Cek opsi auto discover jika IP default belum diubah
    if target_ip == "AUTO" or target_ip == "":
        found = tester.discover()
        if not found:
            print("[WARN] Discovery gagal. Silakan masukkan IP manual.")
            tester.target_ip = input("Masukkan IP ESP32: ").strip()

    try:
        run_interactive(tester)
    finally:
        tester.close()


if __name__ == "__main__":
    main()
