import config
import numpy as np
from PIL import Image
from pathlib import Path

def compute_channel_stats(
    images_dir=config.IMG_DIR,
):
    image_paths = sorted(Path(images_dir).glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPG images found in {images_dir}")

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    total_images = len(image_paths)

    for processed, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB").resize(
                (config.image_w, config.image_h), Image.BILINEAR
            )
        img = np.asarray(image, dtype=np.float64)
        channel_sum += img.sum(axis=(0, 1))
        channel_sq_sum += (img ** 2).sum(axis=(0, 1))
        pixel_count += img.shape[0] * img.shape[1]
        if processed % 1000 == 0 or processed == total_images:
            progress = processed / total_images * 100
            print(
                f"\r이미지 처리: {processed:,}/{total_images:,} ({progress:.1f}%)",
                end="\n" if processed == total_images else "",
                flush=True,
            )

    mean = channel_sum / pixel_count
    var = (channel_sq_sum / pixel_count) - (mean ** 2)
    std = np.sqrt(var)

    return mean, std, total_images

if __name__ == "__main__":
    mean, std, image_count = compute_channel_stats()
    print(f"전체 이미지 수: {image_count}")
    print("채널별 평균값 (R, G, B):", mean/255.0)
    print("채널별 표준편차 (R, G, B):", std/255.0)
