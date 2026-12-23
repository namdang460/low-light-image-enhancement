import cv2

from algorithms.improved_algorithm import enhance_image as enhance_v1


# Ham khu nhieu anh
def denoise_image(image):

    # Chuyen RGB sang BGR
    image_bgr = cv2.cvtColor(
        image, cv2.COLOR_RGB2BGR
    )

    # Khu nhieu bang Non-Local Means
    denoised = cv2.fastNlMeansDenoisingColored(
        image_bgr,
        None,
        h=5,
        hColor=12,
        templateWindowSize=7,
        searchWindowSize=21
    )

    # Chuyen BGR ve RGB
    result = cv2.cvtColor(
        denoised, cv2.COLOR_BGR2RGB
    )

    return result


# Ham tang cuong anh cai tien V2
def enhance_image(image):

    # Xu ly bang thuat toan cai tien V1
    result_v1 = enhance_v1(image)

    # Khu nhieu sau khi tang sang
    result_v2 = denoise_image(result_v1)

    return result_v2