
import cv2
from pathlib import Path


# Duong dan cac thu muc
input_folder = Path("data/LOL-v2/Real_captured/Train/Low")
output_folder = Path("results/original")

extensions = [".jpg", ".jpeg", ".png", ".bmp"]

image_files = sorted([
    file for file in input_folder.iterdir()
    if file.suffix.lower() in extensions
])


# Kiem tra tung anh
success = 0
failed = 0
missing = 0

for image_path in image_files:

    output_path = output_folder / (image_path.stem + "_enhanced.png")

    # Kiem tra anh ket qua co ton tai khong
    if not output_path.exists():
        missing += 1
        print("Thieu anh:", output_path.name)
        continue

    # Doc anh dau vao va dau ra
    original = cv2.imread(str(image_path))
    result = cv2.imread(str(output_path))

    if original is None or result is None:
        failed += 1
        print("Anh bi loi:", image_path.name)
        continue

    # Kiem tra kich thuoc
    if original.shape[:2] != result.shape[:2]:
        failed += 1
        print("Sai kich thuoc:", image_path.name)
        continue

    success += 1


# Tong hop ket qua
print("\n===== KET QUA KIEM TRA =====")
print("Tong so anh dau vao:", len(image_files))
print("Anh hop le:", success)
print("Anh bi loi:", failed)
print("Anh bi thieu:", missing)
