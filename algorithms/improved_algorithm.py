import cv2
import numpy as np

from algorithms.original_algorithm import enhance_image as enhance_original


# Ham hieu chinh Gamma thich nghi
def adaptive_gamma(v, target=0.55):

    # Chuan hoa kenh V ve [0, 1]
    v_normalized = v.astype(np.float32) / 255.0

    # Tinh do sang trung binh
    mean_v = v_normalized.mean()

    # Neu anh den hoan toan hoac da du sang
    if mean_v <= 0 or mean_v >= target:
        return v

    # Tinh Gamma thich nghi
    gamma = np.log(target) / np.log(mean_v)

    # Gioi han Gamma de tranh tang sang qua muc
    gamma = np.clip(gamma, 0.4, 1.0)

    # Hieu chinh Gamma
    enhanced_v = 255 * np.power(v_normalized, gamma)

    # Gioi han gia tri pixel
    enhanced_v = np.clip(enhanced_v, 0, 255)

    return np.rint(enhanced_v).astype(np.uint8)


# Ham tang cuong anh cai tien V1
def enhance_image(image):

    # Buoc 1: Xu ly bang thuat toan goc
    original_result = enhance_original(image)

    # Buoc 2: Chuyen RGB sang HSV
    hsv_image = cv2.cvtColor(
        original_result, cv2.COLOR_RGB2HSV
    )

    # Buoc 3: Tach cac kenh H, S, V
    h = hsv_image[:, :, 0]
    s = hsv_image[:, :, 1]
    v = hsv_image[:, :, 2]

    # Buoc 4: Hieu chinh Gamma tren kenh V
    improved_v = adaptive_gamma(v)

    # Buoc 5: Hop nhat cac kenh
    hsv_result = cv2.merge((h, s, improved_v))

    # Buoc 6: Chuyen HSV ve RGB
    result = cv2.cvtColor(
        hsv_result, cv2.COLOR_HSV2RGB
    )

    return result