import cv2
import numpy as np


def calculate_mli(gray):
    # Tinh do sang trung binh tren anh da chuan hoa [0, 1]
    mli = gray.mean()
    return mli


def calculate_ci(gray):
    # Tinh do tuong phan bang do lech chuan tren anh [0, 1]
    ci = gray.std()
    return ci


def calculate_entropy(gray):
    # Tinh histogram cua anh xam 8-bit
    histogram = np.bincount(gray.ravel(), minlength=256)

    probabilities = histogram / gray.size
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(probabilities * np.log2(probabilities))
    return entropy


def calculate_ag(gray):
    # Chuyen anh sang kieu float32 de tinh toan
    gray = gray.astype(np.float32)

    # Tinh gradient theo chieu ngang
    gx = np.zeros(gray.shape, dtype=np.float32)
    gx[:, :-1] = gray[:, 1:] - gray[:, :-1]

    # Tinh gradient theo chieu doc
    gy = np.zeros(gray.shape, dtype=np.float32)
    gy[:-1, :] = gray[1:, :] - gray[:-1, :]

    # Tinh do lon gradient
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # Tinh do sac net trung binh
    ag = magnitude.mean()
    return ag


def calculate_metrics(image):
    # Chuyen anh RGB sang anh xam 8-bit
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Chuan hoa anh xam tu [0, 255] ve [0, 1]
    gray_normalized = gray.astype(np.float32) / 255.0

    # Tinh cac chi so danh gia
    mli = calculate_mli(gray_normalized)
    ci = calculate_ci(gray_normalized)
    entropy = calculate_entropy(gray)
    ag = calculate_ag(gray_normalized)

    return {
        "MLI": mli,
        "CI": ci,
        "E": entropy,
        "AG": ag
    }