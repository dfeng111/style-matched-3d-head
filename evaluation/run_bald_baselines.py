"""Isolated M2 baseline runner (Hunyuan3D-2 / TripoSG) on the bald benchmark portraits.

Runs inside WSL (~/.venvs/hy3d for hunyuan3d2; ~/.venvs/triposg for triposg).
Reads:  outputs/bald_baselines/inputs/<stem>_rgba.png
Writes: outputs/bald_baselines/{hunyuan3d2,triposg}/<stem>.glb, <stem>.json, <stem>_views.jpg, summary.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import m2_candidates as M2C  # noqa: E402
from render_mesh import render_views, thickness_stats  # noqa: E402

BASE = Path("outputs/bald_baselines")
IN_DIR = BASE / "inputs"


def score_mesh_isolated(mesh, rgba: Image.Image, cid: str, out_dir: Path) -> dict:
    target, target_grad = M2C.input_targets(rgba, M2C.VIEW_SIZE)
    views = render_views(mesh, size=M2C.VIEW_SIZE)
    scores = {name: round(M2C.iou(M2C.norm_mask(mask, M2C.VIEW_SIZE), target), 3) for name, (_, mask) in views.items()}
    best = max(scores, key=scores.get)

    f_img, f_mask = views[M2C.FRONT]
    params = M2C.canonical_params(f_mask, M2C.VIEW_SIZE)
    front = M2C.warp(f_mask, params, M2C.VIEW_SIZE, Image.NEAREST)
    f_lum = np.asarray(f_img.convert("L"), np.float32) / 255.0
    render_grad = M2C.warp(M2C.gradient_map(f_lum), params, M2C.VIEW_SIZE, Image.BILINEAR)
    structure = round(M2C.ncc(target_grad, render_grad, target | front), 3)

    e = sorted(float(v) for v in mesh.extents)
    flatness = round(e[0] / e[2], 3)
    front_area = max(1, views[M2C.FRONT][1].sum())
    side_ratio = round(max(views["+x"][1].sum(), views["-x"][1].sum()) / front_area, 3)
    th = thickness_stats(mesh)
    reasons = []
    if flatness < M2C.FLAT_THRESHOLD:
        reasons.append("flat")
    if side_ratio < M2C.SIDE_RATIO_MIN:
        reasons.append("thin-side")
    if th["thick_cv"] < M2C.THICK_CV_MIN:
        reasons.append("uniform-thickness")
    if th["solid_frac"] < M2C.SOLID_FRAC_MIN:
        reasons.append("hollow")
    degenerate = bool(reasons)
    score = 0.0 if degenerate else round(M2C.W_IOU * scores[M2C.FRONT] + M2C.W_STRUCT * max(structure, 0.0), 3)

    S = M2C.VIEW_SIZE
    sheet = Image.new("RGB", (len(views) * (S + 8), S + 36), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    for i, (name, (img, _)) in enumerate(views.items()):
        sheet.paste(img, (i * (S + 8), 0))
        tag = f"{name}  IoU {scores[name]:.2f}" + ("  (front)" if name == M2C.FRONT else "") + ("  <- best" if name == best else "")
        d.text((i * (S + 8) + 6, S + 8), tag, fill=(40, 40, 40))
    d.text(
        (6, S + 22),
        f"flatness {flatness:.2f}  side {side_ratio:.2f}  thick-cv {th['thick_cv']:.2f}  solid {th['solid_frac']:.2f}"
        + (f"  DEGENERATE({','.join(reasons)})" if degenerate else "")
        + f"   structure {structure:.2f}   score {score:.2f}",
        fill=(40, 40, 40),
    )
    sheet.save(out_dir / f"{cid}_views.jpg", quality=90)

    return dict(
        id=cid,
        front_iou=scores[M2C.FRONT],
        best_view=best,
        best_iou=scores[best],
        flatness=flatness,
        side_ratio=side_ratio,
        thick_cv=round(float(th["thick_cv"]), 3),
        solid_frac=round(float(th["solid_frac"]), 3),
        degenerate=degenerate,
        reasons=reasons,
        structure=structure,
        score=score,
        n_verts=int(len(mesh.vertices)),
        n_faces=int(len(mesh.faces)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["hunyuan3d2", "triposg"])
    ap.add_argument("--stems", nargs="+", default=["A01", "A02", "A03", "A04", "A05"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-faces", type=int, default=40000)
    args = ap.parse_args()

    out_dir = BASE / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.time()
    print(f"[{args.model}] Loading model...", flush=True)
    model = M2C.load_model(args.model)
    print(f"[{args.model}] Loaded in {time.time() - t_load:.1f}s", flush=True)

    summary = {}
    for stem in args.stems:
        rgba = Image.open(IN_DIR / f"{stem}_rgba.png").convert("RGBA")
        t0 = time.time()
        print(f"[{args.model}] Generating {stem}...", flush=True)
        mesh = model(rgba, steps=args.steps, seed=args.seed)
        mesh = M2C.clean_mesh(mesh, max_faces=args.max_faces)
        mesh.export(out_dir / f"{stem}.glb")
        info = score_mesh_isolated(mesh, rgba, stem, out_dir)
        info["elapsed_s"] = round(time.time() - t0, 1)
        summary[stem] = info
        (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(
            f"  -> {stem}: {info['elapsed_s']}s | front_iou={info['front_iou']} | flat={info['flatness']} "
            f"| side={info['side_ratio']} | solid={info['solid_frac']} | degen={info['degenerate']} {info['reasons']}",
            flush=True,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.model}] ALL DONE -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
