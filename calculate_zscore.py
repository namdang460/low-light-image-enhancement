import csv
import numpy as np
from pathlib import Path


# ==========================================
# 1. CAU HINH DUONG DAN
# ==========================================

input_file = Path(
    "results/comparison/final_test_summary.csv"
)

output_file = Path(
    "results/comparison/zscore_comparison.csv"
)


# ==========================================
# 2. DANH SACH CHI SO
# ==========================================

metric_names = [
    "MLI",
    "CI",
    "E",
    "AG"
]


# ==========================================
# 3. KET QUA CAC THUAT TOAN CUA GIANG VIEN
# ==========================================

reference_methods = {
    "AWF": {
        "MLI": 0.3317,
        "CI": 0.1963,
        "E": 7.2184,
        "AG": 0.1052
    },

    "AGCWD": {
        "MLI": 0.2259,
        "CI": 0.2085,
        "E": 6.8703,
        "AG": 0.0793
    },

    "SDD": {
        "MLI": 0.2425,
        "CI": 0.1192,
        "E": 6.5764,
        "AG": 0.0240
    },

    "CLAHE": {
        "MLI": 0.1948,
        "CI": 0.1273,
        "E": 6.4399,
        "AG": 0.0647
    },

    "RRM": {
        "MLI": 0.2724,
        "CI": 0.0922,
        "E": 6.2910,
        "AG": 0.0207
    }
}


# ==========================================
# 4. DOC KET QUA FINAL TU FILE CSV
# ==========================================

final_metrics = None

with open(
    input_file,
    "r",
    encoding="utf-8-sig"
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        if row["Version"] == "Final":

            final_metrics = {
                key: float(row[key + "_Mean"])
                for key in metric_names
            }

            break


if final_metrics is None:

    raise ValueError(
        "Khong tim thay ket qua Final!"
    )


# Tong hop cac thuat toan
all_methods = reference_methods.copy()

all_methods["Final V5-B"] = final_metrics


# ==========================================
# 5. HAM TINH MEAN VA STANDARD DEVIATION
# ==========================================

def calculate_statistics(methods):

    means = {}
    stds = {}

    for key in metric_names:

        values = [
            metrics[key]
            for metrics in methods.values()
        ]

        means[key] = float(
            np.mean(values)
        )

        stds[key] = float(
            np.std(values, ddof=0)
        )

    return means, stds


# ==========================================
# 6. HAM TINH Z-SCORE
# ==========================================

def calculate_zscore(metrics, means, stds):

    z_scores = {}

    for key in metric_names:

        # Cong thuc z = (x - mu) / sigma
        if stds[key] == 0:

            z_scores[key] = 0.0

        else:

            z_scores[key] = (
                metrics[key] - means[key]
            ) / stds[key]

    # Tinh z-score tong hop
    average_z = float(np.mean([
        z_scores[key]
        for key in metric_names
    ]))

    return z_scores, average_z


# ==========================================
# 7. TINH Z-SCORE THEO MOC CO DINH
# ==========================================

# Chi su dung 5 thuat toan cua giang vien
reference_means, reference_stds = (
    calculate_statistics(reference_methods)
)

fixed_results = []

for name, metrics in all_methods.items():

    z_scores, average_z = calculate_zscore(
        metrics,
        reference_means,
        reference_stds
    )

    fixed_results.append({
        "Method": name,
        "Z_MLI": z_scores["MLI"],
        "Z_CI": z_scores["CI"],
        "Z_E": z_scores["E"],
        "Z_AG": z_scores["AG"],
        "Z_Average": average_z
    })


# Sap xep giam dan
fixed_results.sort(
    key=lambda row: row["Z_Average"],
    reverse=True
)


# ==========================================
# 8. TINH LAI Z-SCORE CHO CA 6 PHUONG PHAP
# ==========================================

all_means, all_stds = calculate_statistics(
    all_methods
)

recomputed_results = []

for name, metrics in all_methods.items():

    z_scores, average_z = calculate_zscore(
        metrics,
        all_means,
        all_stds
    )

    recomputed_results.append({
        "Method": name,
        "Z_MLI": z_scores["MLI"],
        "Z_CI": z_scores["CI"],
        "Z_E": z_scores["E"],
        "Z_AG": z_scores["AG"],
        "Z_Average": average_z
    })


recomputed_results.sort(
    key=lambda row: row["Z_Average"],
    reverse=True
)


# ==========================================
# 9. IN BANG XEP HANG
# ==========================================

def print_ranking(title, results):

    print(f"\n===== {title} =====")

    print(
        f"{'Phuong phap':<15}"
        f"{'Z_MLI':>10}"
        f"{'Z_CI':>10}"
        f"{'Z_E':>10}"
        f"{'Z_AG':>10}"
        f"{'Z_Avg':>10}"
        f"{'Hang':>7}"
    )

    for rank, row in enumerate(results, start=1):

        print(
            f"{row['Method']:<15}"
            f"{row['Z_MLI']:>10.4f}"
            f"{row['Z_CI']:>10.4f}"
            f"{row['Z_E']:>10.4f}"
            f"{row['Z_AG']:>10.4f}"
            f"{row['Z_Average']:>10.4f}"
            f"{rank:>7}"
        )


print_ranking(
    "Z-SCORE THEO MOC CO DINH",
    fixed_results
)

print_ranking(
    "Z-SCORE TINH LAI TREN 6 PHUONG PHAP",
    recomputed_results
)


# ==========================================
# 10. KIEM TRA MOC AWF
# ==========================================

final_score = next(
    row["Z_Average"]
    for row in fixed_results
    if row["Method"] == "Final V5-B"
)

awf_score = next(
    row["Z_Average"]
    for row in fixed_results
    if row["Method"] == "AWF"
)

print("\n===== SO SANH VOI MOC AWF =====")

print(f"Final V5-B: {final_score:.4f}")

print(f"AWF: {awf_score:.4f}")

print(
    f"Chenh lech: {final_score - awf_score:+.4f}"
)

if final_score > 1.45:

    print("Final vuot nguong 1.45 theo moc co dinh!")

else:

    print("Final chua vuot nguong 1.45.")


# ==========================================
# 11. LUU KET QUA CSV
# ==========================================

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Mode",
        "Method",
        "Z_MLI",
        "Z_CI",
        "Z_E",
        "Z_AG",
        "Z_Average",
        "Rank"
    ])

    for mode, results in [
        ("Fixed Reference", fixed_results),
        ("Recomputed", recomputed_results)
    ]:

        for rank, row in enumerate(results, start=1):

            writer.writerow([
                mode,
                row["Method"],
                row["Z_MLI"],
                row["Z_CI"],
                row["Z_E"],
                row["Z_AG"],
                row["Z_Average"],
                rank
            ])


print("\nHoan thanh tinh Z-score!")

print("Da luu ket qua tai:", output_file)