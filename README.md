# ALEGRO — AI-Based Rescue Robot System

**ALEGRO** is an AI-based object detection and robotic gripper control system developed for the Kontes Robot SAR Indonesia (KRSRI).

The system integrates YOLOv8 object detection, Raspberry Pi 5, ESP32, and a PCA9685 servo controller to support victim detection and robotic gripper operations.

---

## Project Overview

ALEGRO is designed to assist a search and rescue robot in identifying objects in its environment, particularly victims, and providing visual alignment information to guide the robot's gripper.

The system uses a lightweight YOLOv8 model trained on a custom KRSRI dataset. Inference is deployed on a Raspberry Pi 5, while gripper control is handled separately by an ESP32 through UDP communication over Wi-Fi.

### Main Features

- Real-time object detection using YOLOv8.
- Custom object classification for KRSRI scenarios.
- Victim detection and target localization.
- Gripper alignment guidance based on object coordinates.
- UDP communication between Raspberry Pi 5 and ESP32.
- Servo control using PCA9685.
- Optimized inference using the NCNN model format.

---

## System Architecture

```text
              USB WEBCAM
                   |
                   v
             RASPBERRY PI 5
                   |
             YOLOv8 Detection
                   |
          Victim Localization
                   |
          Alignment Processing
                   |
             UDP Wi-Fi
                   |
                   v
                ESP32
                   |
                I2C
                   |
                PCA9685
                   |
             Servo Motors
                   |
                   v
              ROBOT GRIPPER
```

---

## Hardware Components

| Component | Function |
|---|---|
| Raspberry Pi 5 | Main processing unit and AI inference |
| USB Webcam | Real-time image acquisition |
| ESP32 DevKit V1 | Gripper communication and control |
| PCA9685 | PWM servo controller |
| Servo Motor 1 | Robotic arm movement |
| Servo Motor 2 | Gripper open/close mechanism |

### Communication Configuration

| Parameter | Configuration |
|---|---|
| Raspberry Pi | UDP Client |
| ESP32 | UDP Server |
| ESP32 UDP Port | 4210 |
| Raspberry Pi UDP Port | 4211 |
| PCA9685 Interface | I2C |
| I2C SDA | GPIO 21 |
| I2C SCL | GPIO 22 |
| PCA9685 Address | 0x41 |
| PWM Frequency | 50 Hz |

---

## AI Object Detection

The project uses **YOLOv8n** (You Only Look Once Version 8 Nano) for object detection.

### Detection Classes

| Class ID | Class Name |
|---|---|
| 0 | Dummy |
| 1 | Korban |
| 2 | Tangga |

The primary target for gripper guidance is the `Korban` class.

### Model Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv8n |
| Epochs | 300 |
| Image Size | 640 × 640 |
| Batch Size | 8 |
| Device | NVIDIA GPU |
| Workers | 0 |
| Early Stopping Patience | 20 |

### Training Output

The trained model is saved in:

```text
runs/
└── KRSRI_YOLOv8n/
    └── weights/
        ├── best.pt
        └── last.pt
```

---

## Software Requirements

### Development Environment

- Python
- Ultralytics YOLOv8
- OpenCV
- PyTorch
- NumPy
- Raspberry Pi OS / Debian
- Arduino IDE

### Python Dependencies

Install the main Python packages using:

```bash
pip install ultralytics opencv-python numpy
```

For training with NVIDIA GPU, install a compatible CUDA-enabled PyTorch build according to the official PyTorch installation instructions.

---

## Installation and Usage

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/ALEGRO.git
cd ALEGRO
```

Replace `USERNAME` with your GitHub username.

### 2. Create Python Environment

For Windows:

```powershell
python -m venv yolo-env
.\yolo-env\Scripts\Activate.ps1
```

For Raspberry Pi:

```bash
python3 -m venv ~/yolo-env
source ~/yolo-env/bin/activate
```

### 3. Train the YOLOv8 Model

Run the training script:

```bash
python train.py
```

Make sure the dataset path in `train.py` points to the correct `data.yaml` file.

### 4. Run Object Detection

For image testing:

```bash
python test_image.py
```

For webcam detection:

```bash
python test_webcam.py
```

For the Raspberry Pi real-time detection program, use the corresponding optimized inference script included in the repository.

---

## Raspberry Pi 5 Deployment

The trained model can be deployed to Raspberry Pi 5.

The project uses the NCNN format to improve inference performance on ARM-based hardware.

Expected model directory:

```text
best_ncnn_model/
```

Activate the Python environment and run the inference program:

```bash
cd ~/yolo_krsri
source ~/yolo-env/bin/activate
python testweb_v2.py
```

The actual model path and script filename should match the files available in the deployment directory.

---

## ESP32 UDP Gripper Communication

The Raspberry Pi communicates with the ESP32 using UDP over a shared Wi-Fi network.

### Network Configuration

The ESP32 acts as a UDP server, while the Raspberry Pi sends commands to the ESP32.

```text
Raspberry Pi 5                  ESP32
     |                            |
     |-------- PING ------------->|
     |<------- PONG --------------|
     |                            |
     |-------- LOCK ------------->|
     |<------- ACK ---------------|
     |                            |
     |<------- DONE --------------|
```

### Supported Commands

| Command | Description |
|---|---|
| `PING` | Check ESP32 communication |
| `STATUS` | Request gripper status |
| `ARM_PREPARE` | Prepare the arm for gripping |
| `LOCK` | Execute victim gripping sequence |
| `ARM_RELEASE` | Execute victim release sequence |
| `ARM_STANDBY` | Return gripper to standby position |
| `ALIGN_L` | Alignment status: left |
| `ALIGN_R` | Alignment status: right |

### UDP Configuration

Configure the ESP32 IP address in the Raspberry Pi program:

```python
ESP32_IP = "YOUR_ESP32_IP"
ESP32_UDP_PORT = 4210
RASPI_UDP_PORT = 4211
```

Make sure both devices are connected to the same local Wi-Fi network.

---

## Repository Structure

The following is the intended organization of the project:

```text
ALEGRO/
│
├── train.py
├── test_image.py
├── test_webcam.py
│
├── testweb_v2.py
├── testweb_v2_serial(1).py
├── test_grip_udp.py
│
├── Dataset KRSRI/
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
│
├── runs/
│   └── KRSRI_YOLOv8n/
│       └── weights/
│
├── best_ncnn_model/
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: This is a reference structure. Adjust filenames and directories to match the actual repository contents.*

---

## Performance

The project has been tested on Raspberry Pi 5 using different inference formats.

| Model Format | Average Inference Time | Approx. FPS |
|---|---:|---:|
| PyTorch (.pt) | ~300 ms | ~3 FPS |
| NCNN FP32 | ~73.54 ms | ~13.60 FPS |
| NCNN FP16 | ~74.15 ms | ~13.49 FPS |
| ONNX INT8 | ~130.26 ms | ~7.68 FPS |

Based on these tests, NCNN provides the best measured inference performance for the current Raspberry Pi 5 configuration.

*Performance may vary depending on camera configuration, image processing, and system load.*

---

## Development Goals

- [x] Custom YOLOv8 object detection model.
- [x] Training on a custom KRSRI dataset.
- [x] Deployment to Raspberry Pi 5.
- [x] NCNN model optimization.
- [x] Real-time webcam detection.
- [x] Victim alignment guidance.
- [x] ESP32 UDP communication prototype.
- [ ] Full integration of AI detection and gripper operation.
- [ ] Further optimization and testing on the complete robot.

---

## Author

**ALEGRO Development Team**

Project: KRSRI — Kontes Robot SAR Indonesia

---

*Developed for AI-assisted victim detection and robotic manipulation in search and rescue applications.*
