"""Build clean bald head + neck RGBA cutouts of the five benchmark portraits: the background-free inputs of the
Hunyuan3D-2 and TripoSG baselines, in the same input domain as the VRoid pipeline.

Reads:  data/anime_benchmark/refs_anime/<id>.png (the five bald input portraits)
Writes: outputs/bald_baselines/inputs/<id>_rgba.png, <id>_white.png (relative to the working directory)
"""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "data" / "anime_benchmark" / "refs_anime"
OUT = Path("outputs/bald_baselines/inputs")


def extract_clean_head_rgba(path: Path) -> tuple[Image.Image, Image.Image]:
    """Cut the head out of one portrait: flood-fill the uniform backdrop and the dark shirt from the image
    borders, keep the largest remaining component and soften the alpha edge, preserving eyes and skin. Returns
    (RGBA cutout, preview on white).
    """
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    H, W = arr.shape[:2]

    corners = np.concatenate([arr[:12, :12].reshape(-1, 3), arr[:12, -12:].reshape(-1, 3)], axis=0)
    bg_rgb = np.median(corners, axis=0)

    dist_bg = np.linalg.norm(arr.astype(np.float32) - bg_rgb[None, None, :], axis=2)

    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    dark_like = (dist_bg < 28.0) | ((lum < 72.0) & (np.arange(H)[:, None] > int(H * 0.68)))

    seed_mask = np.zeros((H + 2, W + 2), np.uint8)
    work = dark_like.astype(np.uint8) * 255
    for x in range(W):
        if work[0, x] == 255 and seed_mask[1, x + 1] == 0:
            cv2.floodFill(work, seed_mask, (x, 0), 128)
        if work[H - 1, x] == 255 and seed_mask[H, x + 1] == 0:
            cv2.floodFill(work, seed_mask, (x, H - 1), 128)
    for y in range(H):
        if work[y, 0] == 255 and seed_mask[y + 1, 1] == 0:
            cv2.floodFill(work, seed_mask, (0, y), 128)
        if work[y, W - 1] == 255 and seed_mask[y + 1, W] == 0:
            cv2.floodFill(work, seed_mask, (W - 1, y), 128)

    fg = (work != 128).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == best).astype(np.uint8)

    alpha = (fg * 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    alpha[fg == 1] = np.maximum(alpha[fg == 1], 240)
    alpha[alpha < 20] = 0

    rgba = np.dstack([arr, alpha])
    im_rgba = Image.fromarray(rgba, "RGBA")

    bg_w = Image.new("RGB", (W, H), (255, 255, 255))
    bg_w.paste(im_rgba, (0, 0), im_rgba)
    return im_rgba, bg_w


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previews = []
    for cid in ("A01", "A02", "A03", "A04", "A05"):
        rgba, white = extract_clean_head_rgba(REFS / f"{cid}.png")
        rgba.save(OUT / f"{cid}_rgba.png")
        white.save(OUT / f"{cid}_white.png")
        previews.append(white.resize((256, 256), Image.LANCZOS))
        print(f"Prepared {cid}: alpha fg pct = {(np.asarray(rgba)[...,3] > 127).mean()*100:.1f}%")
    strip = Image.new("RGB", (256 * 5, 256), (255, 255, 255))
    for i, im in enumerate(previews):
        strip.paste(im, (i * 256, 0))
    strip.save(OUT / "_preview_inputs_white.jpg", quality=92)


if __name__ == "__main__":
    main()
