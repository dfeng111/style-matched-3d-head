"""M1 extension: per-pixel surface normals of the portrait.

Marigold normals (diffusers, prs-eth/marigold-normals-v1-1) run on the M1 cut-out composited on white; the
mean normal over the M1 face mask gives an apparent yaw / pitch, and the dense map is a loss term in the M3
fitter. Convention: camera space, x right, y up, z toward the viewer (OpenGL style), values in [-1, 1].

Writes: outputs/m1/<stem>_normals.npy (float16, H x W x 3), _normals.png (visualisation), _normals.json
Usage: python module2_vroid_fitter/m1_normals.py [<stem> ...] [--sheet]   (default: all M1 stems)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import diffusers

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "outputs" / "m1"
MODEL = "prs-eth/marigold-normals-v1-1"


def apparent_pose(normals, face_mask):
    """Mean face normal -> (normal, yaw, pitch), the angles in degrees in the fitter's convention: yaw + = nose
    toward image-right, pitch + = face turned down.
    """
    m = normals[face_mask].mean(0) if face_mask.any() else np.array([0.0, 0.0, 1.0])
    m = m / max(1e-6, np.linalg.norm(m))
    return m, math.degrees(math.atan2(m[0], max(1e-6, m[2]))), math.degrees(math.atan2(-m[1], max(1e-6, m[2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--sheet", action="store_true", help="also write outputs/figures/normals_test.jpg")
    ap.add_argument("--seed", type=int, default=0, help="seed of the Marigold diffusion noise, the same for every image (-1 = unseeded)")
    ap.add_argument("--ensemble", type=int, default=1, help="Marigold ensemble size")
    ap.add_argument("--suffix", default="_normals", help="suffix of the output file names")
    args = ap.parse_args()
    stems = args.stems or sorted(p.stem for p in M1.glob("IMG_*.json") if not p.stem.endswith("_normals"))
    pipe = diffusers.MarigoldNormalsPipeline.from_pretrained(MODEL, variant="fp16", dtype=torch.float16).to("cuda")

    rows = []
    for s in stems:
        rgba = Image.open(M1 / f"{s}_rgba.png").convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, (0, 0), rgba)
        t0 = time.time()
        gen = torch.Generator(device="cuda").manual_seed(args.seed) if args.seed >= 0 else None
        out = pipe(img, ensemble_size=args.ensemble, processing_resolution=768, generator=gen)
        n = np.asarray(out.prediction[0], np.float32)
        vis = pipe.image_processor.visualize_normals(out.prediction)[0]
        np.save(M1 / f"{s}{args.suffix}.npy", n.astype(np.float16))
        vis.save(M1 / f"{s}{args.suffix}.png")
        face = np.asarray(Image.open(M1 / f"{s}_face_mask.png").convert("L")) > 127
        m, yaw, pitch = apparent_pose(n, face)
        info = {"stem": s, "model": MODEL, "mean_face_normal": [round(float(v), 3) for v in m],
                "apparent_yaw_deg": round(yaw, 1), "apparent_pitch_deg": round(pitch, 1), "seconds": round(time.time() - t0, 1),
                "seed": args.seed, "ensemble": args.ensemble}
        (M1 / f"{s}{args.suffix}.json").write_text(json.dumps(info, indent=2))
        rows.append((s, img, vis, info))
        print(f"{s}: {info['seconds']} s, mean face normal {info['mean_face_normal']} -> yaw {yaw:+.0f} pitch {pitch:+.0f}", flush=True)

    if args.sheet:
        S, font = 400, ImageFont.load_default(size=22)
        sheet = Image.new("RGB", (len(rows) * (2 * S + 16), S + 40), (246, 245, 241))
        d = ImageDraw.Draw(sheet)
        for k, (s, img, vis, info) in enumerate(rows):
            sheet.paste(img.resize((S, S), Image.LANCZOS), (k * (2 * S + 16), 0))
            sheet.paste(vis.resize((S, S), Image.LANCZOS), (k * (2 * S + 16) + S + 4, 0))
            d.text((k * (2 * S + 16) + 4, S + 8), f"{s[4:]}  mean face normal -> yaw {info['apparent_yaw_deg']:+.0f}  pitch {info['apparent_pitch_deg']:+.0f}", fill=(40, 40, 40), font=font)
        fig = ROOT / "outputs" / "figures" / "normals_test.jpg"
        sheet.save(fig, quality=90)
        print("saved", fig)


if __name__ == "__main__":
    main()
