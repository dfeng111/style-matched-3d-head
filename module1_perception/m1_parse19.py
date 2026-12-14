"""M1: 19-class anime face parsing with the Danbooru-Parsing BiSeNet (StyleAnime, TOG 2023).

The net is trained on ~512 px face crops, so it runs on the landmark box x 1.6
(module1_perception/m1_landmarks.py) and is pasted back; outside the crop the label is background. Model code:
zllrunning/face-parsing.PyTorch (MIT, third_party/face_parsing_pytorch); weights: the StyleAnime Google Drive
file, saved as third_party/danbooru_parsing/anime_parsing.pth (licence unstated by the authors).

Outputs: outputs/m1/<stem>_parse19.png (labels, see CLASSES), _parse19_vis.png, _parse19.json (pixel counts)
Usage: python module1_perception/m1_parse19.py [<stem> ...] [--figure]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "face_parsing_pytorch"))
from model import BiSeNet  # noqa: E402

M1 = ROOT / "outputs" / "m1"
WEIGHTS = ROOT / "third_party" / "danbooru_parsing" / "anime_parsing.pth"
CLASSES = ["background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear", "ear_r", "nose",
           "mouth", "u_lip", "l_lip", "neck", "neck_l", "cloth", "hair", "hat"]
PALETTE = np.array([[0, 0, 0], [255, 204, 170], [120, 80, 40], [120, 80, 40], [0, 200, 255], [0, 200, 255], [200, 200, 200],
                    [255, 150, 120], [255, 150, 120], [255, 220, 0], [255, 100, 100], [200, 0, 80], [230, 60, 120], [230, 60, 120],
                    [220, 170, 140], [255, 255, 0], [160, 60, 220], [60, 60, 200], [0, 120, 60]], np.uint8)
FACE_LABELS = {1, 2, 3, 4, 5, 6, 10, 11, 12, 13}


def load_net():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = BiSeNet(n_classes=19)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return net.to(dev).eval(), dev


def parse(net, dev, img):
    """19-class labels for a PIL RGB image, computed at 512 x 512 with ImageNet normalisation."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    x = torch.tensor(np.asarray(img.resize((512, 512), Image.BILINEAR)), dtype=torch.float32, device=dev).permute(2, 0, 1)[None] / 255.0
    with torch.no_grad():
        out = net((x - mean) / std)[0]
    lab = out.argmax(1)[0].cpu().numpy().astype(np.uint8)
    return np.asarray(Image.fromarray(lab).resize(img.size, Image.NEAREST))


def run(net, dev, stem):
    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    W, H = img.size
    lpath = M1 / f"{stem}_landmarks28.json"
    box = json.loads(lpath.read_text()).get("box") if lpath.exists() else None
    t0 = time.time()
    lab = np.zeros((H, W), np.uint8)
    if box:
        cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        half = 0.8 * max(box[2] - box[0], box[3] - box[1])
        x0, y0, x1, y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
        lab[y0:y1, x0:x1] = parse(net, dev, img.crop((x0, y0, x1, y1)))
        crop = [x0, y0, x1, y1]
    else:
        lab, crop = parse(net, dev, img), [0, 0, W, H]
    Image.fromarray(lab).save(M1 / f"{stem}_parse19.png")
    Image.fromarray(PALETTE[lab]).save(M1 / f"{stem}_parse19_vis.png")
    counts = {c: int((lab == i).sum()) for i, c in enumerate(CLASSES)}
    info = {"stem": stem, "crop": crop, "seconds": round(time.time() - t0, 2), "pixels": counts,
            "present": [c for c in CLASSES[1:] if counts[c] >= 80]}
    (M1 / f"{stem}_parse19.json").write_text(json.dumps(info, indent=1))
    return info, img, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--figure", action="store_true", help="also write outputs/figures/parser_compare.jpg (the 7-class parser vs the 19-class one)")
    args = ap.parse_args()
    stems = args.stems or sorted(p.stem for p in M1.glob("IMG_*.json") if re.fullmatch(r"IMG_\d+", p.stem))
    net, dev = load_net()
    rows = []
    for s in stems:
        info, img, lab = run(net, dev, s)
        rows.append((s, info, img, lab))
        print(f"{s}: {info['seconds']} s, present: {', '.join(c for c in info['present'] if c not in ('skin', 'hair', 'neck'))}", flush=True)
    if args.figure:
        S, cols, font = 256, 5, ImageFont.load_default(size=18)
        grid = Image.new("RGB", (cols * (3 * S + 20), ((len(rows) + cols - 1) // cols) * (S + 30)), (246, 245, 241))
        d = ImageDraw.Draw(grid)
        for k, (s, info, img, lab) in enumerate(rows):
            ours = Image.open(M1 / f"{s}_parts_vis.png").convert("RGB")
            x, y = (k % cols) * (3 * S + 20), (k // cols) * (S + 30)
            grid.paste(img.resize((S, S), Image.LANCZOS), (x, y))
            grid.paste(ours.resize((S, S), Image.NEAREST), (x + S + 4, y))
            grid.paste(Image.fromarray(PALETTE[lab]).resize((S, S), Image.NEAREST), (x + 2 * S + 8, y))
            parts = [c for c in info["present"] if c in ("nose", "l_brow", "r_brow", "mouth", "u_lip", "l_ear", "r_ear", "eye_g")]
            d.text((x + 2, y + S + 6), f"{s[4:]}   ours (7 cls) | Danbooru-Parsing (19 cls): {', '.join(parts[:5])}", fill=(40, 40, 40), font=font)
        fig = ROOT / "outputs" / "figures" / "parser_compare.jpg"
        grid.save(fig, quality=90)
        print("saved", fig)


if __name__ == "__main__":
    main()
