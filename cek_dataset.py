from pathlib import Path

dataset = Path("Dataset KRSRI 2024 -2-v4i.yolov8")

for split in ["train", "valid", "test"]:
    folder = dataset / split / "images"

    jumlah = len([
        f for f in folder.iterdir()
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    ])

    print(f"{split}: {jumlah} gambar")