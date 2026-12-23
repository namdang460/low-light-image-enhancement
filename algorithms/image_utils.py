
import cv2


def read_image(image_path):
    """
    Doc anh tu duong dan.

    Tham so:
        image_path: Duong dan den tep anh.

    Tra ve:
        Anh RGB neu doc thanh cong.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Khong the doc anh: {image_path}")

    # Chuyen tu BGR sang RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image
