#!/usr/bin/env python3
"""Render VRoid models to anime-style portraits with known 3D ground truth (the evaluation set) and to
toon-render datasets with true surface normals.

Each .vrm is drawn whole (textures, MToon-style shading, alpha by depth peeling) by an orthographic camera
framed on the head, in the canonical frame (face +z).

Usage: python module2_vroid_fitter/render_vroid_portrait.py --raw <vrm dir> [--yaws 0 20] [--normals]
   -> <out>/images/GT_<id>_y<yaw>.png, <out>/gt/GT_<id>_y<yaw>.json (+ _normals.npy, _mask.png with --normals)
Dataset mode: --dataset <split> [--views 12] --raw <vrm dir>
   -> data/toon_normals/<split>/<id>_<k>.png + _n.npy (normals) + _m.png (mask) + meta.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroid_extract_heads as ex  # noqa: E402

OUT_DEFAULT = ROOT / "data" / "eval_gt"
DATASET_DEFAULT = ROOT / "data" / "toon_normals"
dev = "cuda"
LIGHT = np.array([-0.35, 0.45, 1.0])


def load_images(gltf, blob):
    out = []
    for im in gltf.get("images", []):
        bv = gltf["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        arr = np.asarray(Image.open(io.BytesIO(blob[o:o + bv["byteLength"]])).convert("RGBA"), np.float32) / 255.0
        out.append(torch.tensor(arr, device=dev))
    return out


def load_model(path: Path):
    """All primitives of the model with textures and MToon parameters, positions in the canonical frame. Returns
    (primitives, the face skin's positions, the exporter version).
    """
    gltf, blob = ex.parse_glb(path)
    images = load_images(gltf, blob)
    tex_src = [t.get("source") for t in gltf.get("textures", [])]
    mtoon = {m.get("name"): m for m in gltf.get("extensions", {}).get("VRM", {}).get("materialProperties", [])}
    prims, face_pos = [], None
    for mesh in gltf.get("meshes", []):
        for p in mesh.get("primitives", []):
            if "indices" not in p or "TEXCOORD_0" not in p["attributes"]:
                continue
            pos = ex.read_accessor(gltf, blob, p["attributes"]["POSITION"]).astype(np.float32) * ex.FLIP
            uv = ex.read_accessor(gltf, blob, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
            idx = ex.read_accessor(gltf, blob, p["indices"]).astype(np.int64).reshape(-1, 3)
            mat = gltf["materials"][p["material"]] if "material" in p else {}
            pbr = mat.get("pbrMetallicRoughness", {})
            bct = pbr.get("baseColorTexture")
            tex = images[tex_src[bct["index"]]] if bct and tex_src[bct["index"]] is not None else None
            factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), np.float32)
            mp = mtoon.get(mat.get("name"), {})
            fp, vp = mp.get("floatProperties", {}), mp.get("vectorProperties", {})
            alpha_mode = mat.get("alphaMode", "OPAQUE")
            blend = int(fp.get("_BlendMode", {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(alpha_mode, 0)))
            prims.append({"pos": pos, "uv": uv, "idx": idx, "tex": tex, "factor": factor, "blend": blend,
                          "cutoff": float(fp.get("_Cutoff", mat.get("alphaCutoff", 0.5))),
                          "shade": np.array(vp.get("_ShadeColor", [1, 1, 1, 1]), np.float32)[:3],
                          "shade_shift": float(fp.get("_ShadeShift", 0.0)), "shade_toony": float(fp.get("_ShadeToony", 0.9)),
                          "double": bool(mat.get("doubleSided", False)) or int(fp.get("_CullMode", 2)) == 0,
                          "queue": int(mp.get("renderQueue", 3000 if blend == 2 else 2000)),
                          "name": mat.get("name", ""), "mesh": mesh.get("name", "")})
            if mesh.get("name", "").startswith("Face") and "SKIN" in mat.get("name", "") and face_pos is None:
                face_pos = pos[np.unique(idx)]
    if face_pos is None:
        face_pos = np.concatenate([q["pos"] for q in prims if q["mesh"].startswith("Face")]) if any(q["mesh"].startswith("Face") for q in prims) else prims[0]["pos"]
    ver = gltf.get("extensions", {}).get("VRM", {}).get("exporterVersion", "")
    return prims, face_pos, ver


def per_vertex_normals(pos, idx):
    V = torch.tensor(pos, device=dev)
    F = torch.tensor(idx, device=dev)
    fn = torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1)
    n = torch.zeros_like(V)
    for k in range(3):
        n = n.index_add(0, F[:, k], fn)
    return torch.nn.functional.normalize(n, dim=1)


def view_rotation(yaw_deg, pitch_deg):
    """Rotation R = Rx(pitch) . Ry(yaw): turn about the vertical axis, then nod about the camera x axis (+yaw =
    the left side of the character comes toward the viewer, +pitch = face turned down, as in the fitter).
    """
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32, device=dev)
    Rx = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=torch.float32, device=dev)
    return Rx @ Ry


def shade_pixels(base, n_px, light, q, style):
    """Toon shading of one material: style flat | toon (MToon two-tone) | toon3 (three tones) | soft
    (ramp) with the material's own shade colour; cel (hard terminator) | ramp (smooth ramp) with a
    darker, slightly cool shadow colour.
    """
    if style == "flat":
        return base
    ndl = (n_px * light).sum(-1)
    shaded = base * torch.tensor(q["shade"], device=dev)
    if style in ("cel", "ramp"):
        shaded = base * torch.tensor([0.70, 0.66, 0.74], device=dev)
        t = torch.clamp((ndl - 0.45) / 0.12 + 0.5, 0, 1) if style == "cel" else torch.clamp((ndl + 0.2) / 1.1, 0, 1)
        return shaded + (base - shaded) * t[..., None]
    if style == "toon":
        t = torch.clamp((ndl - q["shade_shift"]) / max(1e-3, 0.6 * (1 - q["shade_toony"]) + 0.1) + 0.5, 0, 1)
    elif style == "toon3":
        t = (ndl > q["shade_shift"]).float() * 0.5 + (ndl > q["shade_shift"] + 0.45).float() * 0.5
    else:
        t = torch.clamp(0.35 + 0.65 * (ndl + 0.2) / 1.2, 0, 1)
    return shaded + (base - shaded) * t[..., None]


def render(prims, centre, half, yaw_deg, pitch_deg=0.0, size=1024, style="toon", light=None, bg=(1.0, 1.0, 1.0),
           layers=8, ctx=None, want_normals=False):
    """Orthographic render: x right, y up, camera looking along -z. Returns the uint8 image
    and, with want_normals, the camera-space normal of the first solid fragment per pixel
    (float32 [H,W,3]) and its mask.
    """
    ctx = ctx or dr.RasterizeCudaContext()
    R = view_rotation(yaw_deg, pitch_deg)
    c = torch.tensor(centre, dtype=torch.float32, device=dev)
    lv = np.asarray(LIGHT if light is None else light, np.float64)
    light_t = torch.tensor(lv / np.linalg.norm(lv), dtype=torch.float32, device=dev)
    P, U, N, T, PID, off = [], [], [], [], [], 0
    for pi, q in enumerate(prims):
        V = (torch.tensor(q["pos"], device=dev) - c) @ R.T
        P.append(V)
        U.append(torch.tensor(q["uv"], device=dev))
        N.append(per_vertex_normals(q["pos"], q["idx"]) @ R.T)
        T.append(torch.tensor(q["idx"], device=dev, dtype=torch.int32) + off)
        PID.append(torch.full((len(q["idx"]),), pi, device=dev, dtype=torch.long))
        off += len(V)
    P, U, N, T, PID = torch.cat(P), torch.cat(U), torch.cat(N), torch.cat(T), torch.cat(PID)
    zr = P[:, 2].abs().max() + 1e-3
    clip = torch.stack([P[:, 0] / half, -P[:, 1] / half, -P[:, 2] / zr * 0.5, torch.ones_like(P[:, 0])], 1)[None]
    a, b, cc = clip[0, T[:, 0], :2], clip[0, T[:, 1], :2], clip[0, T[:, 2], :2]
    area = (b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0])
    double = torch.tensor([q["double"] for q in prims], device=dev)[PID]
    back = (area > 0) & ~double
    C = torch.zeros(size, size, 3, device=dev)
    Tr = torch.ones(size, size, 1, device=dev)
    N_out = torch.zeros(size, size, 3, device=dev)
    solid = torch.zeros(size, size, dtype=torch.bool, device=dev)
    with dr.DepthPeeler(ctx, clip, T, resolution=[size, size]) as peeler:
        for _ in range(layers):
            rast, _ = peeler.rasterize_next_layer()
            tri = rast[0, ..., 3].long() - 1
            hit = tri >= 0
            if not hit.any():
                break
            hit &= ~back[tri.clamp(min=0)]
            uv_px, _ = dr.interpolate(U[None], rast, T)
            n_px, _ = dr.interpolate(N[None], rast, T)
            n_px = torch.nn.functional.normalize(n_px[0], dim=-1)
            pid_px = PID[tri.clamp(min=0)]
            rgb = torch.zeros(size, size, 3, device=dev)
            alpha = torch.zeros(size, size, device=dev)
            for pi, q in enumerate(prims):
                m = hit & (pid_px == pi)
                if not m.any():
                    continue
                col = dr.texture(q["tex"][None], uv_px, filter_mode="linear")[0] if q["tex"] is not None else torch.ones(size, size, 4, device=dev)
                col = col * torch.tensor(q["factor"], device=dev)
                a_ = col[..., 3]
                if q["blend"] == 0:
                    a_ = torch.ones_like(a_)
                elif q["blend"] == 1:
                    a_ = (a_ >= q["cutoff"]).float()
                base = shade_pixels(col[..., :3], n_px, light_t, q, style)
                rgb[m] = base[m]
                alpha[m] = a_[m]
            a3 = alpha[..., None]
            C = C + Tr * a3 * rgb
            Tr = Tr * (1 - a3)
            if want_normals:
                new = (alpha >= 0.5) & ~solid
                nn_ = torch.where(n_px[..., 2:3] < 0, -n_px, n_px)
                N_out[new] = nn_[new]
                solid |= new
    C = C + Tr * torch.tensor(bg, dtype=torch.float32, device=dev)
    img = (C.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    if not want_normals:
        return img
    return img, N_out.cpu().numpy(), solid.cpu().numpy()


def head_frame(face_pos, frame=1.15, down=0.42):
    top, chin = face_pos[:, 1].max(), face_pos[:, 1].min()
    head_h = float(top - chin)
    centre = np.array([face_pos[:, 0].mean(), chin + down * head_h, face_pos[:, 2].mean()], np.float32)
    return centre, frame * head_h, head_h


def eval_set(args):
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "gt").mkdir(parents=True, exist_ok=True)
    vrms = sorted(args.raw.glob("*/*.vrm"))
    if args.ids:
        vrms = [p for p in vrms if p.stem in set(args.ids)]
    if args.heads.exists():
        have = {p.stem for p in args.heads.glob("*.npz")}
        vrms = [p for p in vrms if p.stem in have]
    if args.limit:
        vrms = vrms[: args.limit]
    ctx = dr.RasterizeCudaContext()
    n_done = 0
    for p in vrms:
        try:
            prims, face_pos, ver = load_model(p)
        except (ex.SkipModel, KeyError, ValueError) as e:
            print(f"{p.stem}: skipped ({e})")
            continue
        centre, half, head_h = head_frame(face_pos, args.frame)
        style = args.style or ("flat" if args.flat else "toon")
        for yaw in args.yaws:
            stem = f"{args.prefix}_{p.stem}_y{int(round(yaw)):02d}"
            out = render(prims, centre, half, yaw, size=args.size, style=style, ctx=ctx, want_normals=args.normals)
            if args.normals:
                img, nrm, mask = out
                np.save(args.out / "gt" / f"{stem}_normals.npy", nrm.astype(np.float16))
                Image.fromarray((mask * 255).astype(np.uint8)).save(args.out / "gt" / f"{stem}_mask.png")
            else:
                img = out
            Image.fromarray(img).save(args.out / "images" / f"{stem}.png")
            meta = {"model_id": p.stem, "exporter": ver, "yaw_deg": yaw, "pitch_deg": 0.0, "size": args.size,
                    "centre_m": centre.tolist(), "half_size_m": half, "px_per_m": args.size / (2 * half),
                    "face_skin_head_height_m": head_h, "flat": style == "flat", "style": style,
                    "frame": "canonical (face +z), model turned about the vertical axis through centre_m"}
            (args.out / "gt" / f"{stem}.json").write_text(json.dumps(meta, indent=1))
        n_done += 1
        print(f"{p.stem} ({ver}): {len(prims)} primitives, head height {head_h * 1000:.0f} mm, {len(args.yaws)} views", flush=True)
    print(f"rendered {n_done} models -> {args.out / 'images'}")


def dataset(args):
    """Random views of every loadable model, with yaw, pitch, light, shading style, background and framing drawn
    at random: image, true normals, mask and one meta line per sample.
    """
    out = args.dataset_dir / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    vrms = sorted(args.raw.glob("*/*.vrm"))
    if args.limit:
        vrms = vrms[: args.limit]
    ctx = dr.RasterizeCudaContext()
    styles = ["toon", "toon", "toon3", "soft", "flat"]
    done = {p.name[:-6] for p in out.glob("*_n.npy")}
    meta_f = open(out / "meta.jsonl", "a", encoding="utf-8")
    n_img = 0
    for p in vrms:
        draws = [(float(rng.uniform(-args.max_yaw, args.max_yaw)), float(rng.uniform(-args.max_pitch, args.max_pitch)),
                  styles[int(rng.integers(len(styles)))], math.radians(rng.uniform(-70, 70)), math.radians(rng.uniform(5, 65)),
                  rng.random(), tuple(float(v) for v in rng.uniform(0.55, 1.0, 3)), float(rng.uniform(0.8, 1.25)),
                  float(rng.uniform(0.3, 0.55)), float(rng.uniform(-0.12, 0.12))) for _ in range(args.views)]
        if all(f"{p.stem}_{k}" in done for k in range(args.views)):
            n_img += args.views
            continue
        try:
            prims, face_pos, ver = load_model(p)
        except (ex.SkipModel, KeyError, ValueError) as e:
            print(f"{p.stem}: skipped ({e})")
            continue
        for k, (yaw, pitch, style, az, el, bg_draw, bg_col, frame, down, dx) in enumerate(draws):
            name = f"{p.stem}_{k}"
            if name in done:
                continue
            light = [math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)]
            bg = (1.0, 1.0, 1.0) if bg_draw < 0.5 else bg_col
            centre, half, head_h = head_frame(face_pos, frame, down=down)
            centre = centre + np.array([dx * head_h, 0, 0], np.float32)
            img, nrm, mask = render(prims, centre, half, yaw, pitch, size=args.size, style=style, light=light, bg=bg, ctx=ctx, want_normals=True)
            Image.fromarray(img).save(out / f"{name}.png")
            np.save(out / f"{name}_n.npy", nrm.astype(np.float16))
            Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{name}_m.png")
            meta_f.write(json.dumps({"name": name, "model_id": p.stem, "yaw": round(yaw, 2), "pitch": round(pitch, 2), "style": style,
                                     "light": [round(v, 3) for v in light], "frame": round(frame, 3), "exporter": ver}) + "\n")
            n_img += 1
        meta_f.flush()
        print(f"{p.stem}: {args.views} views ({ver})", flush=True)
    meta_f.close()
    print(f"{args.dataset}: {n_img} samples in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "third_party" / "vroid_models" / "raw_test")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--yaws", nargs="*", type=float, default=[0.0, 20.0])
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--frame", type=float, default=1.15, help="half-size of the view in head heights")
    ap.add_argument("--flat", action="store_true", help="no two-tone shading (pure cel colours)")
    ap.add_argument("--style", choices=["flat", "toon", "toon3", "soft", "cel", "ramp"], default=None,
                    help="evaluation-set shading: toon/toon3/soft use the models' own MToon parameters; cel = hard two-tone, ramp = smooth shading")
    ap.add_argument("--normals", action="store_true", help="also write the true normals and mask of each evaluation render")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefix", default="GT", help="stem prefix of the evaluation renders (GTF for a flat-shaded set)")
    ap.add_argument("--heads", type=Path, default=ROOT / "third_party" / "vroid_models" / "heads_test",
                    help="extracted ground-truth heads: only models with one are rendered (evaluation mode)")
    ap.add_argument("--dataset", default=None, help="dataset mode: split name (train / test), random views with true normals")
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DEFAULT)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--max-yaw", type=float, default=35.0)
    ap.add_argument("--max-pitch", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.dataset:
        if args.size == 1024:
            args.size = 512
        dataset(args)
    else:
        eval_set(args)


if __name__ == "__main__":
    main()
