import cv2
import numpy as np
from PIL import Image, ImageOps


TARGET_SIZE = (128, 128)


def _pil_to_rgb(img):
    """Apply EXIF orientation and convert any PIL image cleanly to RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return img.convert("RGB")


def prepare_image_array(source, target_size=TARGET_SIZE, mode="rgb255"):
    """
    Prepare an image (file path, PIL.Image, or RGB/BGR ndarray) into a
    float32 array of shape (height, width, 3) matching training preprocessing.
    """
    if isinstance(source, str):
        with Image.open(source) as pil_img:
            pil_img.load()
            rgb = np.asarray(_pil_to_rgb(pil_img), dtype=np.uint8)
    elif isinstance(source, Image.Image):
        rgb = np.asarray(_pil_to_rgb(source), dtype=np.uint8)
    elif isinstance(source, np.ndarray):
        rgb = source
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    if mode.startswith("bgr"):
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        img = rgb

    height, width = target_size
    src_h, src_w = img.shape[:2]
    interp = cv2.INTER_AREA if (src_h > height or src_w > width) else cv2.INTER_LINEAR
    resized = cv2.resize(img, (width, height), interpolation=interp).astype(np.float32)

    if mode.endswith("255"):
        resized = resized / 255.0

    return resized


def preprocess_image(image_path, target_size=TARGET_SIZE, mode="rgb255"):
    """Load an image from disk and return a (1, H, W, 3) batch tensor."""
    arr = prepare_image_array(image_path, target_size=target_size, mode=mode)
    return np.expand_dims(arr, axis=0)
