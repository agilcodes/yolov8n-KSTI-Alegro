
import serial
import time

esp = serial.Serial(
    "/dev/ttyUSB0",
    115200,
    timeout=1
)

time.sleep(2)

def send_command(command):
    esp.write((command + "\n").encode())
    print("TX:", command)

    time.sleep(0.2)

    while esp.in_waiting:
        response = esp.readline().decode(
            errors="ignore"
        ).strip()

        if response:
            print("ESP32:", response)

send_command("PING")
send_command("STATUS")

# Pengujian penerimaan perintah alignment
send_command("ALIGN_L")
send_command("ALIGN_R")

# Pengujian aktuator:
# Aktifkan satu per satu setelah mekanik diperiksa.
# send_command("ARM_PREPARE")
# send_command("LOCK")
# send_command("ARM_RELEASE")
# send_command("ARM_STANDBY")

esp.close()
