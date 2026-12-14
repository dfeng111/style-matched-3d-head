"""Evaluate every fitted portrait against the drawing itself, at the fitted pose:
  - eye opening: IoU between the projected socket hole (rim polygon) and the drawn sclera + iris opening, per eye, for
    the joint-level fit and the vertex-level result; and the rim-to-outline chamfer in % of face height;
  - face contour (jaw chamfer, % of face height) and landmarks (% of face height) from the fit.

Usage: python evaluation/eval_drawing.py [--m3-dir outputs/m3] [--figure]   -> <m3-dir>/eval_drawing.json, figure
       python evaluation/eval_drawing.py <stem>   -> <m3-dir>/<stem>/eval_drawing.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import m3_eyes  # noqa: E402
from m3_fit_face import load_template  # noqa: E402
from m4_eyes import pose_tensors, project_np, rim_idx, _convex_hull, drawn_eyes  # noqa: E402

M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"


def hole_mask(V, tpl, pose, shape, side):
    rim_xy, _ = project_np(V[rim_idx(tpl, side)], pose)
    pm = Image.new("L", (shape[1], shape[0]), 0)
    hull = rim_xy[_convex_hull(rim_xy)]
    ImageDraw.Draw(pm).polygon([tuple(p) for p in hull], fill=255)
    return np.asarray(pm) > 0, rim_xy


def chamfer(a, b):
    """Symmetric mean nearest-point distance between two (n, 2) point sets."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return 0.5 * (d.min(1).mean() + d.min(0).mean())


def evaluate(stem, m3_dir, tpl):
    pj = m3_dir / stem / "params.json"
    if not pj.exists():
        return None
    params = json.loads(pj.read_text())
    if not params.get("fit_valid", True):
        return None
    pose = pose_tensors(params)
    rgba = Image.open(M0 / f"{stem}.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    rgb = np.asarray(img)
    labels = np.asarray(Image.open(M1 / f"{stem}_parts.png"))
    p19p = M1 / f"{stem}_parse19.png"
    p19 = np.asarray(Image.open(p19p)) if p19p.exists() else None
    f = json.loads((M1 / f"{stem}.json").read_text())
    eyes = [e for e in drawn_eyes(stem, rgb, labels, p19, f) if e is not None and e["ellipse"] is not None]
    raw_fh = float(params.get("face_height_px") or 300.0)
    face_h = abs(raw_fh) if abs(raw_fh) >= 20.0 else 300.0
    out = {"stem": stem, "face_h_px": round(raw_fh, 1), "landmark_pct": params.get("landmark_error_core_px"),
           "jaw_pct": params.get("jaw_chamfer_px"), "mouth_pct": params.get("mouth_error_px"),
           "nose_pct": params.get("landmark_error_px", {}).get("nose"), "line_pct": params.get("line_px"),
           "line_cover": params.get("line_cover"), "eyes_detected": len(eyes)}
    for key in ("landmark_pct", "jaw_pct", "mouth_pct", "nose_pct", "line_pct"):
        if out[key] is not None:
            out[key] = round(100.0 * out[key] / face_h, 2)
    overlays = {}
    for cand, fn in (("fit", "canonical.npz"), ("refined", "refined.npz")):
        p = m3_dir / stem / fn
        if not p.exists():
            continue
        V = np.load(p, allow_pickle=True)["vertices"].astype(np.float32)
        sock_c = {s: project_np(V[rim_idx(tpl, s)], pose)[0].mean(0) for s in ("xneg", "xpos")}
        sides = {"xneg": None, "xpos": None}
        if len(eyes) == 1:
            ys_e, xs_e = np.nonzero(eyes[0]["opening"])
            ec = np.array([xs_e.mean(), ys_e.mean()]) if len(xs_e) else np.asarray(eyes[0]["ellipse"][0])
            best_s = min(("xneg", "xpos"), key=lambda s: float(np.linalg.norm(sock_c[s] - ec)))
            sides[best_s] = eyes[0]
        elif len(eyes) >= 2:
            ecs = []
            for e in eyes[:2]:
                ys_e, xs_e = np.nonzero(e["opening"])
                ecs.append(np.array([xs_e.mean(), ys_e.mean()]) if len(xs_e) else np.asarray(e["ellipse"][0]))
            c00 = np.linalg.norm(sock_c["xneg"] - ecs[0]) + np.linalg.norm(sock_c["xpos"] - ecs[1])
            c01 = np.linalg.norm(sock_c["xneg"] - ecs[1]) + np.linalg.norm(sock_c["xpos"] - ecs[0])
            sides = {"xneg": eyes[0], "xpos": eyes[1]} if c00 <= c01 else {"xneg": eyes[1], "xpos": eyes[0]}
        ious, chs = [], []
        for side, e in sides.items():
            if e is None or e["hair_frac"] > 0.35:
                continue
            hole, rim_xy = hole_mask(V, tpl, pose, rgb.shape[:2], side)
            op = e["opening"]
            inter, union = (hole & op).sum(), (hole | op).sum()
            ious.append(inter / max(1, union))
            chs.append(100.0 * chamfer(rim_xy, m3_eyes.boundary_points(op)) / face_h)
            overlays.setdefault(cand, []).append(rim_xy)
        if ious:
            out[f"{cand}_eye_iou"] = round(float(np.mean(ious)), 3)
            out[f"{cand}_eye_chamfer_pct"] = round(float(np.mean(chs)), 2)
    return out, eyes, overlays, img


def figure(rows_data, path, n=8):
    tiles = []
    for stem, eyes, overlays, img in rows_data[:n]:
        d = ImageDraw.Draw(img)
        for e in eyes:
            ys, xs = np.nonzero(e["opening"] & ~np.pad(e["opening"][1:-1, 1:-1], 1))
            for x, y in zip(xs[::2], ys[::2]):
                d.point((int(x), int(y)), fill=(40, 220, 40))
        for cand, col in (("fit", (255, 220, 0)), ("refined", (255, 40, 40))):
            for rim_xy in overlays.get(cand, []):
                hull = rim_xy[_convex_hull(rim_xy)]
                d.polygon([tuple(p) for p in hull], outline=col)
        boxes = [e["box"] for e in eyes]
        if boxes:
            x0 = min(b[0] for b in boxes) - 40; x1 = max(b[2] for b in boxes) + 40; y0 = min(b[1] for b in boxes) - 60; y1 = max(b[3] for b in boxes) + 60
            img = img.crop((x0, y0, x1, y1))
        tiles.append((stem, img.resize((480, int(480 * img.height / max(1, img.width))))))
    H = max(t.height for _, t in tiles) + 24
    sheet = Image.new("RGB", (480 * len(tiles), H), "white")
    d = ImageDraw.Draw(sheet)
    for i, (stem, t) in enumerate(tiles):
        sheet.paste(t, (i * 480, 24))
        d.text((i * 480 + 4, 4), f"{stem}: drawn opening (green) · fit hole (yellow) · refined hole (red)", fill=(20, 20, 20))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m3-dir", default=str(ROOT / "outputs" / "m3"))
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("stems", nargs="*", help="only these portraits (writes <m3-dir>/<stem>/eval_drawing.json per stem; the aggregate file is left "
                                             "alone)")
    args = ap.parse_args()
    m3_dir = Path(args.m3_dir)
    tpl = load_template()
    rows, rows_data = [], []
    dirs = [m3_dir / s for s in args.stems] if args.stems else sorted(m3_dir.iterdir())
    for p in dirs:
        if not (p / "params.json").exists():
            continue
        r = evaluate(p.name, m3_dir, tpl)
        if r is None:
            continue
        out, eyes, overlays, img = r
        rows.append(out)
        rows_data.append((p.name, eyes, overlays, img))
        print(f"{p.name}: eye IoU fit {out.get('fit_eye_iou', float('nan')):.3f} refined {out.get('refined_eye_iou', float('nan')):.3f}  "
              f"eye chamfer % fit {out.get('fit_eye_chamfer_pct', float('nan')):.2f} refined {out.get('refined_eye_chamfer_pct', float('nan')):.2f}  "
              f"jaw % {out.get('jaw_pct')}  mouth % {out.get('mouth_pct')}  nose % {out.get('nose_pct')}  line % {out.get('line_pct')} cover {out.get('line_cover')}  lm % {out.get('landmark_pct')}", flush=True)
    agg = {}
    for key in ("fit_eye_iou", "refined_eye_iou", "fit_eye_chamfer_pct", "refined_eye_chamfer_pct", "jaw_pct", "mouth_pct", "nose_pct", "line_pct", "line_cover", "landmark_pct"):
        v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        agg[key] = {"mean": round(float(np.mean(v)), 3), "median": round(float(np.median(v)), 3), "n": len(v)} if v else None
    print(json.dumps(agg, indent=1))
    if args.stems:
        for r in rows:
            (m3_dir / r["stem"] / "eval_drawing.json").write_text(json.dumps(r, indent=1))
    else:
        (m3_dir / "eval_drawing.json").write_text(json.dumps({"aggregate": agg, "rows": rows}, indent=1))
    if args.figure and rows_data:
        out = ROOT / "outputs" / "figures" / f"eval_drawing{args.tag}.jpg"
        figure(rows_data, out)
        print("saved", out)


if __name__ == "__main__":
    main()
