"""Dependency-light crop helpers shared by M0 and the outpainting step (NumPy + PIL only, no models)."""
import numpy as np
from PIL import Image

BAR_RANGE = 12


def strip_letterbox(img: Image.Image):
    """Trim uniform-colour bars from the four edges. Returns (cropped image, (left, top))."""
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    h, w = a.shape[:2]

    def is_bar(line):
        return (line.max(axis=(0, 1)) - line.min(axis=(0, 1))).max() < BAR_RANGE

    top, bottom, left, right = 0, h, 0, w
    while top < h // 3 and is_bar(a[top:top + 1]):
        top += 1
    while bottom > h - h // 3 and is_bar(a[bottom - 1:bottom]):
        bottom -= 1
    while left < w // 3 and is_bar(a[:, left:left + 1]):
        left += 1
    while right > w - w // 3 and is_bar(a[:, right - 1:right]):
        right -= 1
    if (top, bottom, left, right) == (0, h, 0, w):
        return img, (0, 0)
    return img.crop((left, top, right, bottom)), (left, top)


def square_crop_box(box, margin, img_w, img_h):
    """Square box centred on `box`, side = margin * max(w, h). May extend past the image."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = margin * max(x1 - x0, y1 - y0)
    return (int(round(cx - side / 2)), int(round(cy - side / 2)),
            int(round(cx + side / 2)), int(round(cy + side / 2)))


def crop_with_padding(img: Image.Image, box):
    """Crop `box`; regions outside the image are filled with the median colour of the visible
    part. Returns (crop, valid mask).
    """
    x0, y0, x1, y1 = box
    a = np.asarray(img.convert("RGB"))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - img.width), max(0, y1 - img.height)
    if any((pad_l, pad_t, pad_r, pad_b)):
        a = np.pad(a, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
    crop = a[y0 + pad_t:y1 + pad_t, x0 + pad_l:x1 + pad_l].copy()
    valid = np.zeros(crop.shape[:2], bool)
    valid[pad_t:crop.shape[0] - pad_b, pad_l:crop.shape[1] - pad_r] = True
    if not valid.all():
        crop[~valid] = np.median(crop[valid].reshape(-1, 3), axis=0).astype(np.uint8)
    return Image.fromarray(crop), valid
