
import cv2
from pathlib import Path

from algorithms.image_utils import read_image
from algorithms.original_algorithm import enhance_image


# Duong dan thu muc anh dau vao va dau ra
input_folder = Path("data/LOL-v2/Real_captured/Test/Low")
output_folder = Path("results/original/test")

# Tao thu muc dau ra neu chua ton tai       
output_folder.mkdir(parents=True, exist_ok=True)


# Lay danh sach anh trong thu muc Low
image_files = sorted([
    file for file in input_folder.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
])


# Kiem tra so luong anh
print("So anh tim thay:", len(image_files))


# Xu ly tung anh
for i, image_path in enumerate(image_files):

    # Doc anh
    image = read_image(image_path)

    # Tang cuong anh bang thuat toan goc
    result = enhance_image(image)

    # Tao ten file ket qua
    output_path = output_folder / (image_path.stem + "_enhanced.png")

    # Chuyen RGB sang BGR de luu bang OpenCV
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    cv2.imwrite(str(output_path), result_bgr)

    print(f"Da xu ly {i + 1}/{len(image_files)}: {image_path.name}")


print("Hoan thanh xu ly anh Test!")
