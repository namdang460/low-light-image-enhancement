from algorithms.improved_algorithm_v5 import enhance_image as enhance_v5


# Bo tham so cuoi cung
CLIP_LIMIT = 2.0
BETA = 0.35
GAIN = 1.22


# Ham tang cuong anh cuoi cung
def enhance_image(image):

    result = enhance_v5(
        image,
        clip_limit=CLIP_LIMIT,
        beta=BETA,
        gain=GAIN
    )

    return result