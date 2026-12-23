import cv2
import numpy as np

from algorithms.improved_algorithm_v2 import enhance_image as enhance_v2


# Ham tang cuong tuong phan V5
def enhance_contrast(
    image,
    clip_limit=2.0,
    beta=0.35,
    gain=1.0,
    return_clip=False
):

    # Chuyen RGB sang LAB
    lab_image = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    )

    # Tach cac kenh L, A, B
    l, a, b = cv2.split(lab_image)

    # Khoi tao CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(8, 8)
    )

    # Ap dung CLAHE
    l_clahe = clahe.apply(l)

    # Hop nhat kenh L goc va L sau CLAHE
    l_fused = cv2.addWeighted(
        l,
        1 - float(beta),
        l_clahe,
        float(beta),
        0
    )

    # Chuyen sang float de tinh toan
    l_float = l_fused.astype(np.float32)

    # Tinh do sang trung binh
    mean_l = l_float.mean()

    # Tang cuong tuong phan toan cuc
    l_enhanced = mean_l + gain * (l_float - mean_l)

    # Tinh ty le pixel vuot khoi [0, 255]
    clip_ratio = np.mean(
        (l_enhanced < 0) | (l_enhanced > 255)
    )

    # Gioi han gia tri pixel
    l_enhanced = np.clip(l_enhanced, 0, 255)

    l_enhanced = np.rint(l_enhanced).astype(np.uint8)

    # Hop nhat cac kenh
    lab_result = cv2.merge(
        (l_enhanced, a, b)
    )

    # Chuyen LAB sang RGB
    result = cv2.cvtColor(
        lab_result, cv2.COLOR_LAB2RGB
    )

    if return_clip:
        return result, float(clip_ratio)

    return result


# Ham tang cuong anh cai tien V5
def enhance_image(
    image,
    clip_limit=2.0,
    beta=0.35,
    gain=1.0
):

    # Xu ly bang thuat toan V2
    result_v2 = enhance_v2(image)

    # Tang cuong tuong phan
    result_v5 = enhance_contrast(
        result_v2,
        clip_limit,
        beta,
        gain
    )

    return result_v5