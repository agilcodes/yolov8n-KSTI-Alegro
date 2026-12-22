#!/bin/bash
# =============================================================================
# START SCRIPT KRSRI HEXAPOD AUTONOMOUS VISION (RASPBERRY PI)
# =============================================================================
# Script ini digunakan untuk menjalankan sistem vision secara otomatis saat booting.
# =============================================================================

# Dapatkan lokasi direktori saat ini
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Cari direktori proyek yang valid
if [ -d "$HOME/yolo_krsri" ]; then
    PROJECT_DIR="$HOME/yolo_krsri"
elif [ -d "/home/astrai/yolo_krsri" ]; then
    PROJECT_DIR="/home/astrai/yolo_krsri"
elif [ -d "/home/pi/alegro" ]; then
    PROJECT_DIR="/home/pi/alegro"
else
    PROJECT_DIR="$SCRIPT_DIR"
fi

cd "$PROJECT_DIR" || exit 1

# Cari python di virtual environment 
   if [ -d "$PROJECT_DIR/yolo-env" ]; then
    PYTHON_EXEC="$PROJECT_DIR/yolo-env/bin/python"
elif [ -d "$HOME/yolo-env" ]; then
    PYTHON_EXEC="$HOME/yolo-env/bin/python"
elif [ -d "$PROJECT_DIR/env" ]; then]-
    PYTHON_EXEC="$PROJECT_DIR/env/bin/python"
else
    PYTHON_EXEC="python3"
fi

echo "[ALEGRO] Menjalankan sistem Vision Korban UDP..."
echo "[ALEGRO] Direktori : $PROJECT_DIR"
echo "[ALEGRO] Python    : $PYTHON_EXEC"

# Jalankan script vision dengan mode auto-lock
exec $PYTHON_EXEC "$PROJECT_DIR/testweb_v2_udp.py" --auto "$@"
