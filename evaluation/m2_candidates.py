"""M2 - initial 3D candidates from image-to-3D models (shape only), with degeneracy checks and a
score against the input cut-out.

A candidate is one (model, input variant, seed) run for one portrait, id = <stem>__<variant>__s<seed>. Per
candidate the mesh (<id>.glb), six-view renders, a silhouette overlay and a json of scores (front silhouette
IoU, degeneracy checks, structure correlation) go to outputs/m2/<model>/; summary.json collects them.

Reads: outputs/m1/<stem>_rgba.png (and _head_mask.png for the head-only input variant)
Usage (in the model's own venv; stems first):
  python evaluation/m2_candidates.py <stem> [<stem> ...] [--model <name>] [--seeds 1 2] | --rescore
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
from render_mesh import render_views, thickness_stats, turntable  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "outputs" / "m1"
M2 = ROOT / "outputs" / "m2"
FRONT = "-z"
VIEW_SIZE = 512
FLAT_THRESHOLD = 0.45
SIDE_RATIO_MIN = 0.35
THICK_CV_MIN = 0.25
SOLID_FRAC_MIN = 0.5
W_IOU, W_STRUCT = 0.6, 0.4

MODELS = {
    "hunyuan3d2": {"kind": "hy3d", "repo": "tencent/Hunyuan3D-2", "subfolder": None},
    "hunyuan3d2mini": {"kind": "hy3d", "repo": "tencent/Hunyuan3D-2mini", "subfolder": "hunyuan3d-dit-v2-mini"},
    "triposg": {"kind": "triposg", "repo": "VAST-AI/TripoSG"},
}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def canonical_params(mask: np.ndarray, size: int):
    """Tight bbox of `mask` and the scaled size / offset that put its longer side at 90% of `size`,
    centred (None for an empty mask).
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    s = (size * 0.9) / max(y1 - y0, x1 - x0)
    w, h = max(1, round((x1 - x0) * s)), max(1, round((y1 - y0) * s))
    return (x0, y0, x1, y1), (w, h), ((size - w) // 2, (size - h) // 2)


def warp(arr: np.ndarray, params, size: int, resample) -> np.ndarray:
    """Apply canonical_params to an image array (bool, uint8 or float32)."""
    if params is None:
        return np.zeros((size, size), arr.dtype)
    (x0, y0, x1, y1), (w, h), (ox, oy) = params
    crop = arr[y0:y1, x0:x1]
    mode = "F" if crop.dtype.kind == "f" else "L"
    im = Image.fromarray(crop.astype(np.float32) if mode == "F" else crop.astype(np.uint8) * (255 if crop.dtype == bool else 1), mode)
    im = im.resize((w, h), resample)
    out = Image.new(mode, (size, size), 0)
    out.paste(im, (ox, oy))
    res = np.asarray(out)
    return res > 127 if arr.dtype == bool else res


def norm_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return warp(mask, canonical_params(mask, size), size, Image.NEAREST)


def gradient_map(gray: np.ndarray) -> np.ndarray:
    """Blurred gradient magnitude of a float image in [0, 1] (PIL cannot blur mode-F images, so scipy)."""
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(gray.astype(np.float32), 1.5)
    gy, gx = np.gradient(g)
    return gaussian_filter(np.hypot(gx, gy), 2.0).astype(np.float32)


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a, b = a[mask], b[mask]
    if a.size < 100 or a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.mean((a - a.mean()) / a.std() * (b - b.mean()) / b.std()))


def load_input(stem: str, variant: str) -> Image.Image:
    """RGBA cut-out for a variant: 'full' = M1 refined alpha; 'head' = alpha restricted to the M1
    head mask; 'outpaint' = the frame-cut region completed by SDXL inpainting, re-matted and
    refined (outputs/m1_outpaint).
    """
    if variant == "outpaint":
        return Image.open(ROOT / "outputs" / "m1_outpaint" / f"{stem}_rgba.png").convert("RGBA")
    rgba = Image.open(M1 / f"{stem}_rgba.png").convert("RGBA")
    if variant == "head":
        a = np.asarray(rgba.getchannel("A")).astype(np.float32)
        head = np.asarray(Image.open(M1 / f"{stem}_head_mask.png").convert("L")) > 127
        a = (a * head).astype(np.uint8)
        arr = np.asarray(rgba).copy()
        arr[..., 3] = a
        rgba = Image.fromarray(arr, "RGBA")
        inputs = M2 / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        rgba.save(inputs / f"{stem}__head.png")
    return rgba


def input_targets(rgba: Image.Image, size: int):
    """Canonical silhouette and gradient map of the input the model saw."""
    alpha = np.asarray(rgba.getchannel("A")) > 127
    params = canonical_params(alpha, size)
    grey = Image.new("RGB", rgba.size, (128, 128, 128))
    grey.paste(rgba, (0, 0), rgba)
    lum = np.asarray(grey.convert("L"), np.float32) / 255.0
    return warp(alpha, params, size, Image.NEAREST), warp(gradient_map(lum), params, size, Image.BILINEAR)


def clean_mesh(mesh, max_faces: int):
    """Clean a generated mesh with trimesh only (a stand-in for hy3dgen's FloaterRemover / DegenerateFaceRemover
    / FaceReducer): drop small floating parts and degenerate faces, then decimate to max_faces.
    """
    import trimesh

    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        diag = np.array([np.linalg.norm(p.extents) for p in parts])
        mesh = trimesh.util.concatenate([p for p, d in zip(parts, diag) if d >= 0.25 * diag.max()])
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    return mesh


class Hy3dModel:
    def __init__(self, repo, subfolder=None):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        kw = {"subfolder": subfolder} if subfolder else {}
        self.pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo, **kw)

    def __call__(self, rgba: Image.Image, steps: int, seed: int):
        import torch
        gen = torch.Generator(device="cuda").manual_seed(seed)
        return self.pipe(image=rgba, num_inference_steps=steps, generator=gen)[0]


class TripoSGModel:
    """TripoSG (VAST): rectified-flow transformer + VAE, pure PyTorch. Called with an RGBA cut-out, a step count
    and a seed; composites the cut-out on white and returns the generated mesh.
    """

    def __init__(self, repo):
        import torch
        from huggingface_hub import snapshot_download
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline
        path = snapshot_download(repo)
        self.pipe = TripoSGPipeline.from_pretrained(path).to("cuda", torch.float16)

    def __call__(self, rgba: Image.Image, steps: int, seed: int):
        import torch
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, (0, 0), rgba)
        out = self.pipe(image=bg, generator=torch.Generator(device="cuda").manual_seed(seed),
                        num_inference_steps=steps, guidance_scale=7.0, use_flash_decoder=False,
                        dense_octree_depth=8, hierarchical_octree_depth=8)
        return out.meshes[0]


def load_model(name: str):
    cfg = MODELS[name]
    if cfg["kind"] == "hy3d":
        return Hy3dModel(cfg["repo"], cfg.get("subfolder"))
    return TripoSGModel(cfg["repo"])


def score_and_preview(mesh, stem: str, variant: str, cid: str, out_dir: Path, gif: bool) -> dict:
    rgba = load_input(stem, variant)
    target, target_grad = input_targets(rgba, VIEW_SIZE)
    views = render_views(mesh, size=VIEW_SIZE)
    scores = {name: round(iou(norm_mask(mask, VIEW_SIZE), target), 3) for name, (_, mask) in views.items()}
    best = max(scores, key=scores.get)

    f_img, f_mask = views[FRONT]
    params = canonical_params(f_mask, VIEW_SIZE)
    front = warp(f_mask, params, VIEW_SIZE, Image.NEAREST)
    f_lum = np.asarray(f_img.convert("L"), np.float32) / 255.0
    render_grad = warp(gradient_map(f_lum), params, VIEW_SIZE, Image.BILINEAR)
    structure = round(ncc(target_grad, render_grad, target | front), 3)

    e = sorted(float(v) for v in mesh.extents)
    flatness = round(e[0] / e[2], 3)
    front_area = max(1, views[FRONT][1].sum())
    side_ratio = round(max(views["+x"][1].sum(), views["-x"][1].sum()) / front_area, 3)
    th = thickness_stats(mesh)
    reasons = []
    if flatness < FLAT_THRESHOLD:
        reasons.append("flat")
    if side_ratio < SIDE_RATIO_MIN:
        reasons.append("thin-side")
    if th["thick_cv"] < THICK_CV_MIN:
        reasons.append("uniform-thickness")
    if th["solid_frac"] < SOLID_FRAC_MIN:
        reasons.append("hollow")
    degenerate = bool(reasons)
    flat = flatness < FLAT_THRESHOLD
    score = 0.0 if degenerate else round(W_IOU * scores[FRONT] + W_STRUCT * max(structure, 0.0), 3)

    S = VIEW_SIZE
    sheet = Image.new("RGB", (len(views) * (S + 8), S + 36), (246, 245, 241))
    d = ImageDraw.Draw(sheet)
    for i, (name, (img, _)) in enumerate(views.items()):
        sheet.paste(img, (i * (S + 8), 0))
        tag = f"{name}  IoU {scores[name]:.2f}" + ("  (front)" if name == FRONT else "") + ("  <- best" if name == best else "")
        d.text((i * (S + 8) + 6, S + 8), tag, fill=(40, 40, 40))
    d.text((6, S + 22), f"flatness {flatness:.2f}  side {side_ratio:.2f}  thick-cv {th['thick_cv']:.2f}  solid {th['solid_frac']:.2f}"
           + (f"  DEGENERATE({','.join(reasons)})" if degenerate else "") + f"   structure {structure:.2f}   score {score:.2f}", fill=(40, 40, 40))
    sheet.save(out_dir / f"{cid}_views.jpg", quality=88)

    ov = np.zeros((S, S, 3), np.uint8) + 40
    ov[target] = (220, 60, 60)
    ov[front] = (60, 90, 220)
    ov[target & front] = (240, 240, 240)
    Image.fromarray(ov).save(out_dir / f"{cid}_overlay.png")
    if gif:
        frames = turntable(mesh, n_frames=24, size=384, start_forward=(0, 0, -1))
        frames[0].save(out_dir / f"{cid}_turntable.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)

    return {"silhouette_iou": scores, "front_view": FRONT, "front_iou": scores[FRONT], "best_view": best,
            "flatness": flatness, "side_ratio": side_ratio, "thick_mean": th["thick_mean"], "thick_cv": th["thick_cv"],
            "solid_frac": th["solid_frac"], "mean_hits": th["mean_hits"],
            "flat": flat, "degenerate": degenerate, "degenerate_reasons": reasons,
            "structure": structure, "score": score}


def candidate_id(stem, variant, seed):
    return f"{stem}__{variant}__s{seed}"


def generate(model, model_name, stem, variant, seed, out_dir, steps, max_faces, gif):
    import torch

    cid = candidate_id(stem, variant, seed)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    mesh = model(load_input(stem, variant), steps, seed)
    t_gen = time.time() - t0
    raw_faces = len(mesh.faces)
    mesh = clean_mesh(mesh, max_faces)
    mesh.export(out_dir / f"{cid}.glb")
    meta = {"id": cid, "stem": stem, "model": model_name, "variant": variant, "seed": seed, "steps": steps,
            "faces_raw": raw_faces, "faces_final": len(mesh.faces), "watertight": bool(mesh.is_watertight),
            "extents": [round(float(e), 3) for e in mesh.extents],
            "seconds_generate": round(t_gen, 1), "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    meta.update(score_and_preview(mesh, stem, variant, cid, out_dir, gif))
    meta["seconds_total"] = round(time.time() - t0, 1)
    (out_dir / f"{cid}.json").write_text(json.dumps(meta, indent=2))
    return meta


def rescore(cid, model_name, out_dir, gif):
    import trimesh

    stem, variant, seed = re.match(r"(.+)__(\w+)__s(\d+)$", cid).groups()
    mesh = trimesh.load(out_dir / f"{cid}.glb", force="mesh")
    p = out_dir / f"{cid}.json"
    meta = json.loads(p.read_text()) if p.exists() else {}
    meta.update({"id": cid, "stem": stem, "model": model_name, "variant": variant, "seed": int(seed)})
    meta.update(score_and_preview(mesh, stem, variant, cid, out_dir, gif))
    p.write_text(json.dumps(meta, indent=2))
    return meta


def migrate_legacy(out_dir: Path):
    """Rename candidate files named <stem>.* to the candidate-id scheme as (full, seed 0) and update the id,
    variant and seed in their json.
    """
    for glb in out_dir.glob("IMG_*.glb"):
        if "__" in glb.stem:
            continue
        cid = candidate_id(glb.stem, "full", 0)
        for suffix in (".glb", ".json", "_views.jpg", "_overlay.png", "_turntable.gif"):
            src = out_dir / f"{glb.stem}{suffix}"
            if src.exists():
                src.rename(out_dir / f"{cid}{suffix}")
        p = out_dir / f"{cid}.json"
        if p.exists():
            meta = json.loads(p.read_text())
            meta.update({"id": cid, "variant": "full", "seed": 0})
            p.write_text(json.dumps(meta, indent=2))


def write_summary(out_dir: Path, results):
    path = out_dir / "summary.json"
    cands = {}
    if path.exists():
        for m in json.loads(path.read_text()):
            m.setdefault("variant", "full"); m.setdefault("seed", 0)
            m["id"] = candidate_id(m["stem"], m["variant"], m["seed"])
            cands[m["id"]] = m
    for m in results:
        cands[m["id"]] = m
    path.write_text(json.dumps(sorted(cands.values(), key=lambda m: m["id"]), indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--model", default="hunyuan3d2", choices=sorted(MODELS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=["full"], choices=["full", "head", "outpaint"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--max-faces", type=int, default=40000)
    ap.add_argument("--gif", action="store_true", help="also write a turntable GIF (slow)")
    ap.add_argument("--rescore", action="store_true", help="re-render and re-score existing .glb files only")
    args = ap.parse_args()

    out_dir = M2 / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    migrate_legacy(out_dir)
    stems = args.stems or sorted(m.group(1) for p in M1.glob("IMG_*_rgba.png")
                                 for m in [re.fullmatch(r"(IMG_\d+)_rgba\.png", p.name)] if m)
    results = []
    if args.rescore:
        for glb in sorted(out_dir.glob("IMG_*__*.glb")):
            if glb.stem.split("__")[0] in stems:
                m = rescore(glb.stem, args.model, out_dir, args.gif)
                results.append(m)
                print(f"{m['id']}: IoU {m['front_iou']:.2f} flat {m['flatness']:.2f} side {m['side_ratio']:.2f} "
                      f"cv {m['thick_cv']:.2f} solid {m['solid_frac']:.2f}{' DEGENERATE' if m['degenerate'] else ''} "
                      f"struct {m['structure']:.2f} score {m['score']:.2f}", flush=True)
    else:
        model = load_model(args.model)
        for s in stems:
            for variant in args.variants:
                for seed in args.seeds:
                    m = generate(model, args.model, s, variant, seed, out_dir, args.steps, args.max_faces, args.gif)
                    results.append(m)
                    print(f"{m['id']}: IoU {m['front_iou']:.2f} flat {m['flatness']:.2f} side {m['side_ratio']:.2f} "
                          f"cv {m['thick_cv']:.2f} solid {m['solid_frac']:.2f}{' DEGENERATE' if m['degenerate'] else ''} "
                          f"struct {m['structure']:.2f} score {m['score']:.2f}  {m['seconds_generate']:.0f}s "
                          f"{m['vram_peak_gb']} GB", flush=True)
    write_summary(out_dir, results)
