"""M0 - preprocessing: portrait -> normalized square head image with transparent background.

Per image: strip letterbox bars, detect the head (anime YOLO, overlapping boxes de-duplicated), take a
hair-aware square crop (the head box plus the character's foreground at head height), upscale small crops
(anime CDC x4), matte the character (ISNet passes on the crop, its flip and the whole image), then resize to
OUT_SIZE and save RGBA + mask + metadata JSON.

Usage: python module1_perception/m0_preprocess.py [image files] [--out outputs/m0]
Default: every file in image/ -> outputs/m0/
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from scipy import ndimage

ort.preload_dlls()

from imgutils.detect import detect_faces, detect_heads  # noqa: E402
from imgutils.segment import get_isnetis_mask  # noqa: E402
from imgutils.upscale import upscale_with_cdc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_SIZE = 1024
MARGIN = 1.35
MAX_MARGIN = 2.0
CROP_PAD = 1.06
MIN_CROP = 512
NMS_IOU = 0.4
FULL_CTX_FRAC = 0.4
ALPHA_LO, ALPHA_HI = 0.2, 0.8
VETO = 0.2
EDGE_BAND_FRAC = 0.02
MATTE_MODE = "edge"


sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
from crop_utils import crop_with_padding, square_crop_box, strip_letterbox  # noqa: E402,F401


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def dedupe(dets):
    """Greedy NMS: keep the highest-scoring box of each overlapping group."""
    dets = sorted(dets, key=lambda d: -d[2])
    kept = []
    for box, label, score in dets:
        if all(iou(box, k[0]) < NMS_IOU for k in kept):
            kept.append((box, label, score))
    return kept


def pick_head(img: Image.Image):
    """Return (box, score, source, number of boxes) for the best head detection; falls back to the face box grown
    to head size, then the whole image.
    """
    heads = dedupe(detect_heads(img))
    if heads:
        box, _, score = heads[0]
        return tuple(int(v) for v in box), float(score), "head", len(heads)
    faces = dedupe(detect_faces(img))
    if faces:
        (x0, y0, x1, y1), _, score = faces[0]
        w, h = x1 - x0, y1 - y0
        box = (x0 - 0.4 * w, y0 - 0.8 * h, x1 + 0.4 * w, y1 + 0.3 * h)
        return tuple(int(v) for v in box), float(score), "face", len(faces)
    return (0, 0, img.width, img.height), 0.0, "none", 0


def hair_aware_crop(box, full_alpha: np.ndarray, img_w: int, img_h: int):
    """Square crop that contains the head box and the character's foreground at head height (hair,
    hats, ornaments): the full-image matte above the neck line and within one head width of the
    box on each side. The side is clamped between MARGIN and MAX_MARGIN times the head box.
    Returns (square box, side / head box size).
    """
    x0, y0, x1, y1 = box
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    ux0, uy0, ux1, uy1 = x0, y0, x1, y1
    ys, xs = np.nonzero(full_alpha > 0.5)
    sel = (ys < y1 + 0.15 * h) & (ys > y0 - 1.0 * h) & (xs > x0 - 1.0 * w) & (xs < x1 + 1.0 * w)
    if sel.any():
        ux0, ux1 = min(x0, int(xs[sel].min())), max(x1, int(xs[sel].max()))
        uy0, uy1 = min(y0, int(ys[sel].min())), max(y1, int(ys[sel].max()))
    cx, cy = (ux0 + ux1) / 2, (uy0 + uy1) / 2
    side = CROP_PAD * max(ux1 - ux0, uy1 - uy0)
    side = float(np.clip(side, MARGIN * max(w, h), MAX_MARGIN * max(w, h)))
    cx = float(np.clip(cx, x1 - side / 2, x0 + side / 2)) if side >= w else cx
    cy = float(np.clip(cy, y1 - side / 2, y0 + side / 2)) if side >= h else cy
    sq = (int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(cx + side / 2)), int(round(cy + side / 2)))
    return sq, round(side / max(w, h), 3)


def matte(crop: Image.Image, sq, full_alpha=None, mode: str = "edge"):
    """Soft alpha in [0, 1] for `crop` from three ISNet passes: the crop, its horizontal flip and (with
    full_alpha) the whole image. mode 'min': per-pixel minimum; mode 'edge': the crop pass, where the
    other passes veto confident background (< VETO) and semi-transparent values are kept only in a
    band around confident foreground.
    """
    m = np.clip(get_isnetis_mask(crop), 0, 1)
    m_flip = np.clip(np.fliplr(get_isnetis_mask(crop.transpose(Image.FLIP_LEFT_RIGHT))), 0, 1)
    m_full = None
    if full_alpha is not None:
        x0, y0, x1, y1 = sq
        H, W = full_alpha.shape
        pad = ((max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W)))
        full = np.pad(full_alpha, pad, mode="constant")[y0 + pad[0][0]:y1 + pad[0][0], x0 + pad[1][0]:x1 + pad[1][0]]
        m_full = np.asarray(Image.fromarray((np.clip(full, 0, 1) * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR)) / 255
    if mode == "min":
        alpha = np.minimum(m, m_flip)
        return np.minimum(alpha, m_full) if m_full is not None else alpha
    alpha = m.copy()
    veto = (m_flip < VETO) & (m < 0.9)
    if m_full is not None:
        veto |= (m_full < VETO) & (m < 0.9)
    alpha[veto] = 0.0
    conf = alpha > 0.75
    band = ndimage.binary_dilation(conf, iterations=max(8, int(EDGE_BAND_FRAC * crop.width)))
    alpha[(~band) & (alpha < 0.75)] = 0.0
    return alpha


def preprocess(path: Path, out_dir: Path):
    t0 = time.time()
    orig = Image.open(path).convert("RGB")
    img, (bar_l, bar_t) = strip_letterbox(orig)

    box, score, source, n_boxes = pick_head(img)
    full_alpha = np.clip(get_isnetis_mask(img), 0, 1)
    sq, margin_eff = hair_aware_crop(box, full_alpha, img.width, img.height)
    crop, valid = crop_with_padding(img, sq)

    scale = 1.0
    if min(crop.size) < MIN_CROP:
        crop = upscale_with_cdc(crop)
        scale = crop.width / (sq[2] - sq[0])
        valid = np.asarray(Image.fromarray(valid.astype(np.uint8) * 255).resize(crop.size, Image.NEAREST)) > 127

    crop_frac = (sq[2] - sq[0]) * (sq[3] - sq[1]) / (img.width * img.height)
    alpha = matte(crop, sq, full_alpha=full_alpha if crop_frac >= FULL_CTX_FRAC else None, mode=MATTE_MODE)
    alpha = np.clip((alpha - ALPHA_LO) / (ALPHA_HI - ALPHA_LO), 0, 1)
    alpha = (alpha * 255).astype(np.uint8)
    alpha[~valid] = 0

    rgba = np.dstack([np.asarray(crop), alpha])
    out = Image.fromarray(rgba, "RGBA").resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.save(out_dir / f"{path.stem}.png")
    out.getchannel("A").save(out_dir / f"{path.stem}_mask.png")

    dbg = img.copy()
    d = ImageDraw.Draw(dbg)
    lw = max(2, img.width // 300)
    d.rectangle(box, outline=(0, 160, 255), width=lw)
    d.rectangle(sq, outline=(255, 140, 0), width=lw)
    dbg.save(out_dir / f"{path.stem}_box.jpg", quality=85)

    meta = {
        "source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "orig_size": orig.size,
        "letterbox_offset": [bar_l, bar_t],
        "stripped_size": img.size,
        "head_box": box, "head_score": round(score, 3), "box_source": source, "n_boxes_after_nms": n_boxes,
        "crop_box": sq, "crop_margin": margin_eff, "matte_mode": MATTE_MODE,
        "upscaled": scale > 1, "upscale_factor": round(scale, 3),
        "head_px_in_source": max(box[2] - box[0], box[3] - box[1]),
        "out_size": OUT_SIZE,
        "out_to_orig_scale": round(OUT_SIZE / (sq[2] - sq[0]), 5),
        "mask_coverage": round(float((alpha > 127).mean()), 3),
        "full_context_mask": bool(crop_frac >= FULL_CTX_FRAC),
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / f"{path.stem}.json").write_text(json.dumps(meta, indent=2))
    return meta


def contact_sheet(out_dir: Path, metas, path: Path, cell=256):
    """Contact sheet, per image side by side: source with boxes | result over a checkerboard."""
    cols = 5
    rows = (len(metas) + cols - 1) // cols
    cw, ch = cell * 2 + 8, cell + 30
    sheet = Image.new("RGB", (cols * (cw + 16), rows * (ch + 8)), (246, 245, 241))
    draw = ImageDraw.Draw(sheet)
    checker = Image.new("RGB", (cell, cell), (200, 200, 200))
    cd = ImageDraw.Draw(checker)
    for y in range(0, cell, 16):
        for x in range(0, cell, 16):
            if (x // 16 + y // 16) % 2 == 0:
                cd.rectangle((x, y, x + 15, y + 15), fill=(235, 235, 235))

    for i, m in enumerate(metas):
        stem = Path(m["source"]).stem
        x, y = (i % cols) * (cw + 16), (i // cols) * (ch + 8)
        src = Image.open(out_dir / f"{stem}_box.jpg")
        src.thumbnail((cell, cell))
        sheet.paste(src, (x + (cell - src.width) // 2, y + (cell - src.height) // 2))
        res = Image.open(out_dir / f"{stem}.png").resize((cell, cell), Image.LANCZOS)
        tile = checker.copy()
        tile.paste(res, (0, 0), res)
        sheet.paste(tile, (x + cell + 8, y))
        tag = f"{stem}  {m['head_px_in_source']}px  x{m.get('crop_margin', MARGIN)}" + ("  up x4" if m["upscaled"] else "")
        draw.text((x + 4, y + cell + 6), tag, fill=(60, 60, 60))
    sheet.save(path, quality=88)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", help="image files; default: every file in image/")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "m0"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    paths = [Path(p) for p in args.inputs] or sorted(p for p in (ROOT / "image").iterdir() if p.is_file())
    metas = []
    for p in paths:
        m = preprocess(p, out_dir)
        metas.append(m)
        flag = " UP" if m["upscaled"] else ""
        print(f"{p.name:16s} {m['box_source']:4s} score={m['head_score']:.2f} head={m['head_px_in_source']:4d}px "
              f"cover={m['mask_coverage']:.2f} {m['seconds']:.1f}s{flag}")
    (out_dir / "summary.json").write_text(json.dumps(metas, indent=2))
    contact_sheet(out_dir, metas, out_dir / "contact_sheet.jpg")
    print("summary ->", out_dir / "summary.json")
