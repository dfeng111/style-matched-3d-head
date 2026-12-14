"""M1 - feature extraction on M0 head crops: a 7-class part segmentation, head / face / hair masks, the refined
alpha, semantic landmarks and coarse pose estimates.

Landmarks are derived from the part masks and anime eye boxes; the pose numbers are coarse
heuristics meant to initialise M2 / M3.

Reads: outputs/m0/<stem>.png + .json
Writes outputs/m1/: <stem>_parts.png, _parts_vis.png, _{head,face,hair}_mask.png, _rgba.png,
  _{face,hair,head}_rgba.png, <stem>.json, <stem>_vis.jpg, summary.json, contact_sheet.jpg
Usage: python module1_perception/m1_features.py [stems]   (default: all of outputs/m0)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

ort.preload_dlls()
from imgutils.detect import detect_eyes  # noqa: E402

from anime_face_seg import CLASSES, PALETTE, labels_to_image, segment_probs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M0 = ROOT / "outputs" / "m0"
C = {name: i for i, name in enumerate(CLASSES)}
HEAD_CLASSES = [C["hair"], C["eye"], C["mouth"], C["face"], C["skin"]]
BG_PROB = 0.6
MIN_PART_FRAC = 0.0005
MOUTH_PROB, MOUTH_MIN_PX = 0.25, 40

def composite_grey(rgba: Image.Image) -> Image.Image:
    img = Image.new("RGB", rgba.size, (128, 128, 128))
    img.paste(rgba, (0, 0), rgba)
    return img


def largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def keep_components_touching(mask: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Keep only the connected components of `mask` that overlap `region`."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    hits = np.unique(lab[region & (lab > 0)])
    return np.isin(lab, hits[hits > 0])


def centroid(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None


def to_source(pt, meta):
    """Map a point in the 1024 crop to the original image (undo resize, crop, letterbox)."""
    if pt is None:
        return None
    s = meta["out_to_orig_scale"]
    cx0, cy0 = meta["crop_box"][:2]
    lx, ly = meta["letterbox_offset"]
    return [round(pt[0] / s + cx0 + lx, 1), round(pt[1] / s + cy0 + ly, 1)]


def extract(stem: str, out_dir: Path, m0_dir: Path = M0):
    t0 = time.time()
    meta = json.loads((m0_dir / f"{stem}.json").read_text())
    rgba = Image.open(m0_dir / f"{stem}.png").convert("RGBA")
    alpha0 = np.asarray(rgba.getchannel("A")) / 255.0
    img = composite_grey(rgba)
    H, W = alpha0.shape

    probs = segment_probs(img)
    labels = probs.argmax(0).astype(np.uint8)
    labels[alpha0 < 0.5] = C["background"]
    head_core = largest_component(np.isin(labels, HEAD_CLASSES))
    for k in (C["eye"], C["mouth"], C["face"], C["skin"]):
        stray = (labels == k) & ~keep_components_touching(labels == k, ndimage.binary_dilation(head_core, iterations=8))
        labels[stray] = C["background"]

    bg_conf = probs[C["background"]] > BG_PROB
    border = np.zeros_like(bg_conf)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bg_remove = keep_components_touching(bg_conf, border) & ~ndimage.binary_fill_holes(head_core)
    alpha = alpha0.copy()
    alpha[bg_remove] = 0.0
    vis = alpha > 0.5

    face_cls = labels == C["face"]
    if face_cls.mean() < 0.005:
        face_cls = face_cls | (labels == C["skin"])
    face_mask = (face_cls | np.isin(labels, [C["eye"], C["mouth"]])) & vis
    if face_mask.any():
        core = ndimage.binary_dilation(largest_component(face_mask), iterations=15)
        face_mask = ndimage.binary_fill_holes(keep_components_touching(face_mask, core))
        fx0, fy0, fx1, fy1 = bbox(face_mask)
        fw = max(1, fx1 - fx0)
        y_cap = fy1 + 0.05 * max(1, fy1 - fy0)
        win = np.zeros_like(vis)
        win[: int(min(H, y_cap)), max(0, int(fx0 - 0.15 * fw)): int(min(W, fx1 + 0.15 * fw))] = True
        extra = (labels == C["skin"]) & vis & win
        face_mask = ndimage.binary_fill_holes(keep_components_touching(face_mask | extra, core))
        cx = int(round((fx0 + fx1) / 2))
        band = slice(max(0, cx - max(8, int(0.05 * fw))), min(W, cx + max(8, int(0.05 * fw)) + 1))
        rows = np.nonzero((face_cls & vis)[:, band].any(axis=1))[0]
        if len(rows):
            cy1 = int(rows.max())
            face_mask[int(min(H, cy1 + 0.05 * max(1, cy1 - fy0))):, :] = False
    hair_mask = (labels == C["hair"]) & vis
    if hair_mask.any() and face_mask.any():
        hair_mask = keep_components_touching(hair_mask, ndimage.binary_dilation(face_mask, iterations=40))
    chin_line = bbox(face_mask)[3] if face_mask.any() else H
    near_face = ndimage.binary_dilation(face_mask, iterations=30) if face_mask.any() else np.zeros_like(vis)
    head_skin = (labels == C["skin"]) & vis & near_face
    head_skin[int(min(H, chin_line + 0.03 * H)):, :] = False
    head_mask = face_mask | hair_mask | head_skin | (np.isin(labels, [C["eye"], C["mouth"]]) & vis)
    head_mask = ndimage.binary_fill_holes(largest_component(head_mask)) if head_mask.any() else head_mask

    dets = sorted(detect_eyes(img), key=lambda d: -d[2])
    eye_boxes = [tuple(int(v) for v in b) for b, _, s in dets[:2] if s > 0.3]
    eyes = []
    for (x0, y0, x1, y1) in eye_boxes:
        sub = np.zeros_like(head_mask)
        sub[y0:y1, x0:x1] = labels[y0:y1, x0:x1] == C["eye"]
        c = centroid(sub) or ((x0 + x1) / 2, (y0 + y1) / 2)
        eyes.append({"box": [x0, y0, x1, y1], "center": [round(c[0], 1), round(c[1], 1)], "source": "detector"})
    if len(eyes) < 2:
        lab, n = ndimage.label(labels == C["eye"])
        sizes = ndimage.sum(labels == C["eye"], lab, range(1, n + 1)) if n else []
        for k in np.argsort(sizes)[::-1]:
            if sizes[k] < 150 or len(eyes) == 2:
                break
            blob = lab == k + 1
            c = centroid(blob)
            if any(e["box"][0] <= c[0] <= e["box"][2] and e["box"][1] <= c[1] <= e["box"][3] for e in eyes):
                continue
            eyes.append({"box": bbox(blob), "center": [round(c[0], 1), round(c[1], 1)], "source": "parsing"})
    eyes.sort(key=lambda e: e["center"][0])

    def part(k):
        m = labels == k
        return m if m.mean() >= MIN_PART_FRAC else np.zeros_like(m)

    face = face_mask
    face_bb = bbox(face)
    face_c = centroid(face)
    chin = forehead = None
    if face_bb and face_c:
        col = face[:, max(0, int(face_c[0]) - 8): int(face_c[0]) + 8].any(axis=1)
        ys = np.nonzero(col)[0]
        chin, forehead = (float(face_c[0]), float(ys.max())), (float(face_c[0]), float(ys.min()))

    mouth_p = (probs[C["mouth"]] > MOUTH_PROB) & (alpha > 0.5)
    if face.any():
        mouth_p &= ndimage.binary_erosion(face, iterations=6)
    eye_line = np.mean([e["center"][1] for e in eyes]) if eyes else None
    lab, n = ndimage.label(mouth_p)
    best, best_size = None, 0
    for k in range(1, n + 1):
        blob = lab == k
        size = int(blob.sum())
        if size < MOUTH_MIN_PX:
            continue
        cx, cy = centroid(blob)
        if eye_line is not None and chin:
            fh = chin[1] - eye_line
            if not (eye_line + 0.45 * fh <= cy <= chin[1] - 0.02 * fh):
                continue
        if face_bb and abs(cx - face_c[0]) > 0.2 * (face_bb[2] - face_bb[0]):
            continue
        if size > best_size:
            best, best_size = blob, size
    mouth = centroid(best) if best is not None else None

    roll = yaw = pitch = None
    if len(eyes) == 2:
        (lx, ly), (rx, ry) = eyes[0]["center"], eyes[1]["center"]
        roll = math.degrees(math.atan2(ry - ly, rx - lx))
        iod = math.hypot(rx - lx, ry - ly)
        if face_c and face_bb and iod > 1:
            mid_x = (lx + rx) / 2
            left = face[:, : int(mid_x)].sum()
            right = face[:, int(mid_x):].sum()
            yaw = float(np.clip(45 * (right - left) / max(1, left + right), -45, 45))
            rel = ((ly + ry) / 2 - face_bb[1]) / max(1, face_bb[3] - face_bb[1])
            pitch = float(np.clip(60 * (rel - 0.45), -45, 45))

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(labels).save(out_dir / f"{stem}_parts.png")
    labels_to_image(labels).save(out_dir / f"{stem}_parts_vis.png")
    Image.fromarray((head_mask * 255).astype(np.uint8)).save(out_dir / f"{stem}_head_mask.png")
    Image.fromarray((face_mask * 255).astype(np.uint8)).save(out_dir / f"{stem}_face_mask.png")
    Image.fromarray((hair_mask * 255).astype(np.uint8)).save(out_dir / f"{stem}_hair_mask.png")
    refined = np.asarray(rgba).copy()
    refined[..., 3] = (alpha * 255).astype(np.uint8)
    Image.fromarray(refined, "RGBA").save(out_dir / f"{stem}_rgba.png")
    for name, m in (("face", face_mask), ("hair", hair_mask), ("head", head_mask)):
        part_rgba = refined.copy()
        part_rgba[..., 3] = (alpha * m * 255).astype(np.uint8)
        Image.fromarray(part_rgba, "RGBA").save(out_dir / f"{stem}_{name}_rgba.png")

    feats = {
        "stem": stem, "size": [W, H],
        "eyes": eyes,
        "mouth": [round(mouth[0], 1), round(mouth[1], 1)] if mouth else None,
        "chin": [round(chin[0], 1), round(chin[1], 1)] if chin else None,
        "forehead": [round(forehead[0], 1), round(forehead[1], 1)] if forehead else None,
        "face_bbox": face_bb, "head_bbox": bbox(head_mask),
        "pose_deg": {"roll": None if roll is None else round(roll, 1),
                     "yaw": None if yaw is None else round(yaw, 1),
                     "pitch": None if pitch is None else round(pitch, 1)},
        "part_fraction": {c: round(float((labels == k).mean()), 4) for c, k in C.items()},
        "mask_fraction": {"face": round(float(face_mask.mean()), 4), "hair": round(float(hair_mask.mean()), 4),
                          "head": round(float(head_mask.mean()), 4)},
        "alpha_removed_by_parsing": round(float(((alpha0 > 0.5) & (alpha <= 0.5)).mean()), 4),
        "source_coords": {"eyes": [to_source(e["center"], meta) for e in eyes],
                          "mouth": to_source(mouth, meta), "chin": to_source(chin, meta)},
        "seconds": round(time.time() - t0, 2),
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(feats, indent=2))

    vis = img.copy()
    tint = labels_to_image(labels).convert("RGBA")
    tint.putalpha(Image.fromarray(((labels != C["background"]) * 90).astype(np.uint8)))
    vis.paste(tint, (0, 0), tint)
    d = ImageDraw.Draw(vis)
    for e in eyes:
        d.rectangle(e["box"], outline=(0, 200, 255), width=3)
        d.ellipse([e["center"][0] - 7, e["center"][1] - 7, e["center"][0] + 7, e["center"][1] + 7], fill=(0, 200, 255))
    for p, col in ((mouth, (255, 255, 255)), (chin, (255, 140, 0)), (forehead, (255, 140, 0))):
        if p:
            d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], fill=col, outline=(0, 0, 0))
    if face_bb:
        d.rectangle(face_bb, outline=(0, 255, 0), width=2)
    font = ImageFont.load_default(size=30)
    txt = f"roll {roll:+.0f}  yaw {yaw:+.0f}  pitch {pitch:+.0f}" if roll is not None else f"{len(eyes)} eye visible"
    d.rectangle([8, 8, 24 + 18 * len(txt), 52], fill=(0, 0, 0))
    d.text((16, 12), txt, fill=(255, 255, 255), font=font)
    vis.save(out_dir / f"{stem}_vis.jpg", quality=88)
    return feats


def contact_sheet(out_dir: Path, stems, path: Path, cell=256):
    cols = 5
    rows = (len(stems) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + 8), rows * (cell + 28)), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    for i, s in enumerate(stems):
        x, y = (i % cols) * (cell + 8), (i // cols) * (cell + 28)
        sheet.paste(Image.open(out_dir / f"{s}_vis.jpg").resize((cell, cell)), (x, y))
        d.text((x + 4, y + cell + 6), s, fill=(60, 60, 60))
    sheet.save(path, quality=88)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*", help="M0 stems (default: all IMG_* stems in outputs/m0)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "m1"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    stems = args.stems or sorted(p.stem for p in M0.glob("IMG_*.json"))
    allf = []
    for s in stems:
        f = extract(s, out_dir)
        allf.append(f)
        pose = f["pose_deg"]
        print(f"{s:9s} eyes={len(f['eyes'])} mouth={'y' if f['mouth'] else '-'} chin={'y' if f['chin'] else '-'} "
              f"roll={pose['roll']} yaw={pose['yaw']} pitch={pose['pitch']} bg_removed={f['alpha_removed_by_parsing']:.3f} "
              f"{f['seconds']:.1f}s")
    (out_dir / "summary.json").write_text(json.dumps(allf, indent=2))
    contact_sheet(out_dir, stems, out_dir / "contact_sheet.jpg")
    print("summary ->", out_dir / "summary.json")
