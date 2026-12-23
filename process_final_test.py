import cv2
from pathlib import Path

from algorithms.image_utils import read_image
from algorithms.final_algorithm import enhance_image


# Duong dan anh Test
input_folder = Path(
    "data/LOL-v2/Real_captured/Test/Low"
)

# Duong dan luu ket qua cuoi cung
output_folder = Path("results/final/test")

output_folder.mkdir(
    parents=True, exist_ok=True
)


# Lay danh sach anh Test
image_files = sorted([
    file for file in input_folder.iterdir()
    if file.suffix.lower() in [
        ".jpg", ".jpeg", ".png", ".bmp"
    ]
])


# Kiem tra so luong
print("So anh Test tim thay:", len(image_files))

if len(image_files) != 100:

    raise ValueError(
        "So luong anh Test khong bang 100!"
    )


# Xu ly tung anh
for i, image_path in enumerate(image_files):

    # Doc anh dau vao
    image = read_image(image_path)

    # Ap dung thuat toan cuoi cung
    result = enhance_image(image)

    # Kiem tra kich thuoc
    if image.shape != result.shape:

        raise ValueError(
            f"Anh sai kich thuoc: {image_path.name}"
        )

    # Tao ten anh ket qua
    output_name = (
        image_path.stem + "_enhanced.png"
    )

    output_path = output_folder / output_name

    # Chuyen RGB sang BGR
    result_bgr = cv2.cvtColor(
        result, cv2.COLOR_RGB2BGR
    )

    # Luu anh
    if not cv2.imwrite(str(output_path), result_bgr):

        raise IOError(
            f"Khong the luu anh: {output_path}"
        )

    print(
        f"Da xu ly {i + 1}/100: "
        f"{image_path.name}"
    )


print("\nHoan thanh xu ly anh Test!")
print("Thuat toan: Final V5-B")
print("ClipLimit: 2.0")
print("Beta: 0.35")
print("Gain: 1.22")
print("Da luu ket qua tai:", output_folder)