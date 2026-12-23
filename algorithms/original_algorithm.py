
import cv2
import numpy as np


# Ham tang cuong do sang
def enhance_brightness(v, illumination, mean_s, alpha):

    k = alpha * mean_s

    max_value = np.maximum(v, illumination)

    enhanced = v * (255 + k) / (max_value + k)

    enhanced = np.clip(enhanced, 0, 255)

    return enhanced.astype(np.uint8)


# Ham tang cuong anh theo thuat toan goc
def enhance_image(image):

    # Chuyen RGB sang HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    h = hsv_image[:, :, 0]
    s = hsv_image[:, :, 1]
    v = hsv_image[:, :, 2]

    # Uoc luong do chieu sang bang Gaussian da ty le
    g15 = cv2.GaussianBlur(v, (0, 0), 15)
    g80 = cv2.GaussianBlur(v, (0, 0), 80)
    g250 = cv2.GaussianBlur(v, (0, 0), 250)

    illumination = (
        g15.astype(np.float32)
        + g80.astype(np.float32)
        + g250.astype(np.float32)
    ) / 3

    # Chuyen V sang float de tinh toan
    v = v.astype(np.float32)

    # Tinh gia tri trung binh kenh S
    mean_s = s.mean()

    # Tao hai anh tang cuong
    s1 = enhance_brightness(v, illumination, mean_s, 0.1)
    s2 = enhance_brightness(v, illumination, mean_s, 1)

    # Chuyen hai anh thanh hai vector
    x1 = s1.flatten().astype(np.float32)
    x2 = s2.flatten().astype(np.float32)

    # Tao ma tran du lieu
    X = np.vstack((x1, x2))

    # Tinh ma tran hiep phuong sai
    X_centered = X - X.mean(axis=1, keepdims=True)

    n = X.shape[1]

    C = (X_centered @ X_centered.T) / n

    # Tim tri rieng va vector rieng
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Chon vector rieng ung voi tri rieng lon nhat
    index = np.argmax(eigenvalues)

    principal_vector = eigenvectors[:, index]

    # Tinh trong so PCA
    weights = principal_vector / principal_vector.sum()

    omega1 = weights[0]
    omega2 = weights[1]

    # Hop nhat hai anh
    fused = omega1 * s1.astype(np.float32) + omega2 * s2.astype(np.float32)

    fused = np.clip(fused, 0, 255).astype(np.uint8)

    # Thay kenh V cu bang kenh V moi
    hsv_result = cv2.merge((h, s, fused))

    # Chuyen HSV tro lai RGB
    result = cv2.cvtColor(hsv_result, cv2.COLOR_HSV2RGB)

    return result
