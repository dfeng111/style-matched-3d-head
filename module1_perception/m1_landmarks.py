"""Detect 28 anime facial landmarks per portrait with hysts/anime-face-detector (HRNetV2, MIT).

Points ("left" = image-left): 0-4 face contour at eye height -> jaw -> chin (2 = chin) -> jaw -> contour; 5-7
  / 8-10 left / right brow; 11-13 left eye upper (outer, top, inner), 14-16 left eye lower; 17-19 / 20-22
  right eye upper / lower; 23 nose tip; 24-27 mouth (left corner, top, right corner, bottom).
Writes: outputs/m1/<stem>_landmarks28.json {box, score, keypoints [[x, y, conf] x 28], nose_offset_frac}
Usage: ~/.venvs/animeface/bin/python module1_perception/m1_landmarks.py [<stem> ...] [--figure]
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import anime_face_detector as afd

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "outputs" / "m1"
GROUPS = {"contour": range(0, 5), "brow_l": range(5, 8), "brow_r": range(8, 11), "eye_l": range(11, 17),
          "eye_r": range(17, 23), "nose": [23], "mouth": range(24, 28)}


ROLL_NORMALISE_DEG = 20.0


def run(detector, stem):
    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    W, H = img.size
    roll = 0.0
    try:
        r = json.loads((M1 / f"{stem}.json").read_text())["pose_deg"]["roll"]
        roll = float(r) if r is not None and abs(r) > ROLL_NORMALISE_DEG else 0.0
    except (OSError, KeyError, ValueError):
        roll = 0.0
    work = img.rotate(roll, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) if roll else img
    bgr = np.asarray(work)[:, :, ::-1].copy()
    t0 = time.time()
    preds = detector(bgr)
    out = {"stem": stem, "n_faces": len(preds), "seconds": round(time.time() - t0, 2), "roll_normalised_deg": roll}
    best = None
    for p in preds:
        box = np.asarray(p["bbox"] if isinstance(p, dict) else p.bbox, float)
        kps = np.asarray(p["keypoints"] if isinstance(p, dict) else p.keypoints, float)
        if best is None or box[4] > best[0][4]:
            best = (box, kps)
    if best is not None:
        box, kps = best
        if roll:
            th = math.radians(roll)
            c, s = math.cos(th), math.sin(th)
            cx, cy = W / 2.0, H / 2.0
            u, v = kps[:, 0] - cx, kps[:, 1] - cy
            kps = kps.copy()
            kps[:, 0] = cx + u * c - v * s
            kps[:, 1] = cy + u * s + v * c
            bx, by = 0.5 * (box[0] + box[2]) - cx, 0.5 * (box[1] + box[3]) - cy
            bw, bh = box[2] - box[0], box[3] - box[1]
            side = max(bw, bh)
            ncx, ncy = cx + bx * c - by * s, cy + bx * s + by * c
            box = np.array([ncx - side / 2, ncy - side / 2, ncx + side / 2, ncy + side / 2, box[4]])
        nose, l, r = kps[23], kps[0], kps[4]
        out.update({"box": [round(float(v), 1) for v in box[:4]], "score": round(float(box[4]), 3),
                    "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(c), 3)] for x, y, c in kps],
                    "nose_offset_frac": round(float((nose[0] - 0.5 * (l[0] + r[0])) / max(1.0, 0.5 * (r[0] - l[0]))), 3)})
    (M1 / f"{stem}_landmarks28.json").write_text(json.dumps(out, indent=1))
    return out, img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--figure", action="store_true", help="also write outputs/figures/anime_landmarks.jpg")
    args = ap.parse_args()
    stems = args.stems or sorted(p.stem for p in M1.glob("IMG_*.json") if re.fullmatch(r"IMG_\d+", p.stem))
    if hasattr(afd, "create_detector"):
        detector = afd.create_detector("yolov3", device="cpu")
    else:
        detector = afd.LandmarkDetector(device="cpu")
    rows = []
    for s in stems:
        out, img = run(detector, s)
        rows.append((s, out, img))
        if "keypoints" in out:
            k = out["keypoints"]
            eye_roll = math.degrees(math.atan2(k[20][1] - k[14][1], k[20][0] - k[14][0]))
            print(f"{s}: score {out['score']:.2f}, nose conf {k[23][2]:.2f}, nose offset {out['nose_offset_frac']:+.2f}, "
                  f"eye-line roll {eye_roll:+.0f} (normalised by {out['roll_normalised_deg']:+.0f}), {out['seconds']} s", flush=True)
        else:
            print(f"{s}: no face", flush=True)
    if args.figure:
        S, cols, font = 300, 5, ImageFont.load_default(size=18)
        grid = Image.new("RGB", (cols * (S + 8), ((len(rows) + cols - 1) // cols) * (S + 28)), (246, 245, 241))
        d = ImageDraw.Draw(grid)
        for k, (s, out, img) in enumerate(rows):
            vis = img.copy()
            dv = ImageDraw.Draw(vis)
            if "keypoints" in out:
                dv.rectangle(out["box"], outline=(80, 140, 255), width=3)
                for i, (x, y, c) in enumerate(out["keypoints"]):
                    col = (255, 60, 60) if i == 23 else (60, 200, 60) if i <= 4 else (255, 200, 0) if i >= 24 else (80, 140, 255)
                    r = 8 if i == 23 else 5
                    dv.ellipse([x - r, y - r, x + r, y + r], fill=col)
            x, y = (k % cols) * (S + 8), (k // cols) * (S + 28)
            grid.paste(vis.resize((S, S), Image.LANCZOS), (x, y))
            d.text((x + 2, y + S + 4), f"{s[4:]}  {'nose %+.2f' % out['nose_offset_frac'] if 'nose_offset_frac' in out else 'no face'}", fill=(40, 40, 40), font=font)
        fig = ROOT / "outputs" / "figures" / "anime_landmarks.jpg"
        grid.save(fig, quality=90)
        print("saved", fig)


if __name__ == "__main__":
    main()
