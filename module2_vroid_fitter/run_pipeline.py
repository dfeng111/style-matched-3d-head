"""One-command demo: run M0 (preprocess) + M1 (features) on a single portrait and build a summary sheet.

Everything the batch pipeline does, for one image, in a self-contained folder outputs/demo/<name>/: m0/ (crop,
mask, box view, metadata), m1/ (parts, head mask, refined RGBA, landmarks, overlay) and summary.jpg (source
with boxes | cut-out | part map | landmarks + pose).

Usage: python module2_vroid_fitter/run_pipeline.py <portrait image> [--out outputs/demo] [--open]
The image may be given as a Windows path when running inside WSL.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
ROOT = Path(__file__).resolve().parents[1]


def to_linux_path(p: str) -> Path:
    """Accept a Windows path (drive letter and colon) when running inside WSL: it is converted with wslpath; any
    other path is returned unchanged.
    """
    if len(p) > 2 and p[1] == ":" and p[2] in "\\/":
        try:
            return Path(subprocess.check_output(["wslpath", "-u", p], text=True).strip())
        except Exception:
            pass
    return Path(p)


def to_windows_path(p: Path) -> str:
    try:
        return subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip()
    except Exception:
        return str(p)


def fit(img: Image.Image, size: int, bg=(246, 245, 241)) -> Image.Image:
    img = img.convert("RGB").copy()
    img.thumbnail((size, size))
    cell = Image.new("RGB", (size, size), bg)
    cell.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return cell


def on_checker(rgba: Image.Image, size: int) -> Image.Image:
    tile = Image.new("RGB", (size, size), (200, 200, 200))
    d = ImageDraw.Draw(tile)
    for y in range(0, size, 24):
        for x in range(0, size, 24):
            if (x // 24 + y // 24) % 2 == 0:
                d.rectangle((x, y, x + 23, y + 23), fill=(235, 235, 235))
    im = rgba.convert("RGBA").resize((size, size), Image.LANCZOS)
    tile.paste(im, (0, 0), im)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo"))
    ap.add_argument("--open", action="store_true", help="open the summary sheet with the Windows default viewer")
    args = ap.parse_args()

    src = to_linux_path(args.image)
    if not src.exists():
        sys.exit(f"image not found: {src}")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", src.stem).strip("_") or "image"
    out_dir = Path(args.out) / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = out_dir / f"{stem}{src.suffix.lower()}"
    shutil.copy(src, inp)

    print(f"[input] {src}  ->  {out_dir}", flush=True)
    t0 = time.time()
    import m0_preprocess as m0
    meta0 = m0.preprocess(inp, out_dir / "m0")
    t1 = time.time()
    import m1_features as m1
    feats = m1.extract(stem, out_dir / "m1", m0_dir=out_dir / "m0")
    t2 = time.time()

    pose = feats["pose_deg"]
    lines = [
        f"M0 {t1 - t0:.1f}s: head {meta0['head_px_in_source']}px (score {meta0['head_score']:.2f})"
        + (", upscaled x4" if meta0["upscaled"] else "") + f", mask coverage {meta0['mask_coverage']:.2f}",
        f"M1 {t2 - t1:.1f}s: eyes {len(feats['eyes'])}, mouth {'yes' if feats['mouth'] else 'no'}, "
        f"chin {'yes' if feats['chin'] else 'no'}, "
        + (f"roll {pose['roll']:+.0f}  yaw {pose['yaw']:+.0f}  pitch {pose['pitch']:+.0f}" if pose["roll"] is not None else "pose n/a (one eye)")
        + f", bg removed by parsing {100 * feats['alpha_removed_by_parsing']:.1f}%",
    ]

    S = 420
    panels = [
        fit(Image.open(out_dir / "m0" / f"{stem}_box.jpg"), S),
        on_checker(Image.open(out_dir / "m0" / f"{stem}.png"), S),
        Image.open(out_dir / "m1" / f"{stem}_parts_vis.png").resize((S, S), Image.NEAREST),
        Image.open(out_dir / "m1" / f"{stem}_vis.jpg").resize((S, S), Image.LANCZOS),
    ]
    titles = ["source + head box", "M0 cut-out", "M1 part map", "M1 landmarks + pose"]
    font = ImageFont.load_default(size=22)
    sheet = Image.new("RGB", (len(panels) * (S + 12) - 12, S + 100), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    for i, (p, t) in enumerate(zip(panels, titles)):
        sheet.paste(p, (i * (S + 12), 28))
        d.text((i * (S + 12) + 4, 4), t, fill=(50, 50, 50), font=font)
    for j, line in enumerate(lines):
        d.text((4, S + 36 + 26 * j), line, fill=(30, 30, 30), font=font)
    sheet_path = out_dir / "summary.jpg"
    sheet.save(sheet_path, quality=90)

    (out_dir / "summary.json").write_text(json.dumps({"m0": meta0, "m1": feats, "seconds": {"m0": round(t1 - t0, 2), "m1": round(t2 - t1, 2)}}, indent=2))
    for line in lines:
        print(line)
    print(f"[result] {to_windows_path(sheet_path)}")
    if args.open:
        subprocess.Popen(["explorer.exe", to_windows_path(sheet_path)])


if __name__ == "__main__":
    main()
