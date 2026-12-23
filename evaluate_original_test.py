
import csv
import numpy as np
from pathlib import Path

from algorithms.image_utils import read_image
from evaluation.metrics import calculate_metrics


# Duong dan thu muc anh dau vao
input_folder = Path("results/original/test")

# Duong dan file luu ket qua
output_folder = Path("results/comparison")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "original_test_metrics.csv"


# Lay danh sach anh trong thu muc
image_files = sorted([
    file for file in input_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
])

print("Tong so anh tim thay:", len(image_files))


# Danh sach luu ket qua cac chi so
results = []


# Xu ly tung anh
for i, image_path in enumerate(image_files):

    # Doc anh
    image = read_image(image_path)

    # Tinh cac chi so danh gia
    metrics = calculate_metrics(image)

    # Luu ket qua
    results.append([
        image_path.name,
        metrics["MLI"],
        metrics["CI"],
        metrics["E"],
        metrics["AG"]
    ])

    print(f"Da danh gia {i + 1}/{len(image_files)}: {image_path.name}")


# Tinh gia tri trung binh cua tung chi so
average_mli = np.mean([row[1] for row in results])
average_ci = np.mean([row[2] for row in results])
average_e = np.mean([row[3] for row in results])
average_ag = np.mean([row[4] for row in results])


# Luu ket qua vao file CSV
with open(output_file, "w", newline="", encoding="utf-8-sig") as file:

    writer = csv.writer(file)

    # Ghi ten cac cot
    writer.writerow(["Image", "MLI", "CI", "E", "AG"])

    # Ghi ket qua tung anh
    writer.writerows(results)

    # Ghi dong gia tri trung binh
    writer.writerow([
        "AVERAGE",
        average_mli,
        average_ci,
        average_e,
        average_ag
    ])


# In ket qua tong hop
print("\n===== KET QUA TRUNG BINH =====")
print("MLI:", average_mli)
print("CI:", average_ci)
print("Entropy:", average_e)
print("AG:", average_ag)

print("\nDa luu ket qua tai:", output_file)
