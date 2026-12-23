import cv2
import csv
import numpy as np
from pathlib import Path

from algorithms.image_utils import read_image
from evaluation.metrics import calculate_metrics


# ==========================================
# 1. CAU HINH DUONG DAN
# ==========================================

input_folder = Path(
    "data/LOL-v2/Real_captured/Test/Low"
)

normal_folder = Path(
    "data/LOL-v2/Real_captured/Test/Normal"
)

original_folder = Path("results/original/test")

final_folder = Path("results/final/test")

output_folder = Path("results/comparison")

output_folder.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# 2. LAY DANH SACH ANH TEST
# ==========================================

image_files = sorted([
    file for file in input_folder.iterdir()
    if file.suffix.lower() == ".png"
])

print("Tong so anh Test:", len(image_files))

if len(image_files) != 100:

    raise ValueError(
        "So luong anh Test khong bang 100!"
    )


# ==========================================
# 3. KHOI TAO DANH SACH KET QUA
# ==========================================

versions = [
    "Input",
    "Original",
    "Final"
]

metric_names = [
    "MLI",
    "CI",
    "E",
    "AG",
    "PSNR"
]

all_results = {
    version: [] for version in versions
}

detail_rows = []


# ==========================================
# 4. HAM DANH GIA ANH
# ==========================================

def evaluate_image(image, normal_image):

    # Kiem tra kich thuoc
    if image.shape != normal_image.shape:

        raise ValueError(
            "Anh va anh Normal khong cung kich thuoc!"
        )

    # Tinh 4 chi so danh gia
    metrics = calculate_metrics(image)

    # Tinh PSNR
    metrics["PSNR"] = cv2.PSNR(
        normal_image, image
    )

    return metrics


# ==========================================
# 5. DANH GIA TUNG ANH TEST
# ==========================================

for i, image_path in enumerate(image_files):

    # Doc anh Low
    low_image = read_image(image_path)

    # Doc anh Normal
    normal_name = "normal" + image_path.name[3:]

    normal_image = read_image(
        normal_folder / normal_name
    )

    # Ten anh ket qua
    output_name = (
        image_path.stem + "_enhanced.png"
    )

    # Doc anh Original
    original_image = read_image(
        original_folder / output_name
    )

    # Doc anh Final
    final_image = read_image(
        final_folder / output_name
    )

    # Tong hop cac phien ban
    images = {
        "Input": low_image,
        "Original": original_image,
        "Final": final_image
    }

    # Danh gia tung phien ban
    for version, image in images.items():

        metrics = evaluate_image(
            image, normal_image
        )

        all_results[version].append(metrics)

        detail_rows.append([
            image_path.name,
            version,
            *[metrics[key] for key in metric_names]
        ])

    print(
        f"Da danh gia {i + 1}/100: "
        f"{image_path.name}"
    )


# ==========================================
# 6. TINH MEAN VA SD
# ==========================================

summary = {}

for version in versions:

    summary[version] = {}

    for key in metric_names:

        values = [
            row[key]
            for row in all_results[version]
        ]

        mean = float(np.mean(values))

        sd = float(
            np.std(values, ddof=1)
        )

        summary[version][key] = {
            "Mean": mean,
            "SD": sd
        }


# ==========================================
# 7. IN KET QUA TRUNG BINH
# ==========================================

print("\n===== KET QUA TRUNG BINH TEST =====")

print(
    f"{'Chi so':<10}"
    f"{'Input':>12}"
    f"{'Original':>12}"
    f"{'Final':>12}"
)

for key in metric_names:

    print(
        f"{key:<10}"
        f"{summary['Input'][key]['Mean']:>12.6f}"
        f"{summary['Original'][key]['Mean']:>12.6f}"
        f"{summary['Final'][key]['Mean']:>12.6f}"
    )


# ==========================================
# 8. IN MEAN + SD
# ==========================================

print("\n===== KET QUA MEAN +/- SD =====")

for version in versions:

    print(f"\n--- {version} ---")

    for key in metric_names:

        mean = summary[version][key]["Mean"]
        sd = summary[version][key]["SD"]

        print(
            f"{key}: {mean:.6f} +/- {sd:.6f}"
        )


# ==========================================
# 9. SO SANH FINAL VOI ORIGINAL
# ==========================================

print("\n===== FINAL SO VOI ORIGINAL =====")

for key in ["MLI", "CI", "E", "AG"]:

    old = summary["Original"][key]["Mean"]

    new = summary["Final"][key]["Mean"]

    improvement = (new - old) / old * 100

    print(
        f"{key}: {improvement:+.2f}%"
    )


# ==========================================
# 10. SO SANH VOI AWF
# ==========================================

awf_metrics = {
    "MLI": 0.3317,
    "CI": 0.1963,
    "E": 7.2184,
    "AG": 0.1052
}

print("\n===== SO SANH VOI MOC AWF =====")

passed = 0

for key, awf_value in awf_metrics.items():

    final_value = summary["Final"][key]["Mean"]

    status = (
        "VUOT" if final_value > awf_value
        else "CHUA VUOT"
    )

    if final_value > awf_value:
        passed += 1

    print(
        f"{key}: "
        f"Final = {final_value:.6f}, "
        f"AWF = {awf_value:.6f}, "
        f"{status}"
    )

print("So chi so vuot moc AWF:", passed, "/ 4")


# ==========================================
# 11. LUU FILE CSV CHI TIET
# ==========================================

detail_file = (
    output_folder / "final_test_details.csv"
)

with open(
    detail_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Version",
        *metric_names
    ])

    writer.writerows(detail_rows)


# ==========================================
# 12. LUU FILE CSV TONG HOP
# ==========================================

summary_file = (
    output_folder / "final_test_summary.csv"
)

with open(
    summary_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    header = ["Version"]

    for key in metric_names:

        header.extend([
            key + "_Mean",
            key + "_SD"
        ])

    writer.writerow(header)

    for version in versions:

        row = [version]

        for key in metric_names:

            row.extend([
                summary[version][key]["Mean"],
                summary[version][key]["SD"]
            ])

        writer.writerow(row)


print("\nHoan thanh danh gia Test!")

print("Ket qua chi tiet:", detail_file)

print("Ket qua tong hop:", summary_file)