"""M4 skin: bake the portrait's own skin pixels onto the face texture of the fitted head.

VRoid's primitives (face skin, mouth, scalp, back of the head) are matched back to the template vertices, so
the deformed head keeps VRoid's UVs. Each texel projects through the fitted pose into the portrait and takes
the drawing's colour when it is front-most, faces the camera and lands on an allowed parse class inside the
matte; unseen texels are mirrored (x -> -x) or filled from the seen colours.

Usage:  python module4_skin_bake/m4_skin.py <stems> [--eye-dir <dir>] [--out <dir>] [--size 1024]
Writes: <out>/<stem>/skin.png, skin_mask.png, mouth.png, skin_sheet.jpg, head.glb, skin.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import m4_eye_geo as G  # noqa: E402
from m3_fit_face import load_template  # noqa: E402
from m4_eyes import FLIP, TEMPLATE_EYE_PRIM, VRM, _acc, _glb, project_np  # noqa: E402

M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
FACE_PRIM, MOUTH_PRIM = 7, 0
BODY_PRIMS = (8, 3)
KEEP19 = (1, 2, 3, 7, 8, 10, 11, 12, 13)
MOUTH_RGB = (118, 48, 52)
DEPTH_TOL = 0.008
FACING_MIN = 0.15
MIRROR_TOL = 0.02
GATE_ERODE = 4
SKINLIKE = 0.22
dev = "cuda"


def vrm_prims(tpl):
    """Face skin, mouth and the two head-skin body primitives of Base_Female.vrm in the
    template's canonical frame, each vertex matched to its template vertex (`tidx`) so a
    deformed head can be posed with VRoid's UVs.
    """
    gl, blob = _glb(VRM)
    meshes = {("Face" if m.get("name", "").startswith("Face") else "Body" if m.get("name", "").startswith("Body") else m.get("name")): m
              for m in gl["meshes"]}

    def prim(mesh, i):
        p = meshes[mesh]["primitives"][i]
        pos = _acc(gl, blob, p["attributes"]["POSITION"]).astype(np.float32) * FLIP
        uv = _acc(gl, blob, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
        idx = _acc(gl, blob, p["indices"]).astype(np.int64).reshape(-1, 3)
        used = np.unique(idx)
        remap = -np.ones(len(pos), np.int64)
        remap[used] = np.arange(len(used))
        return {"pos": pos[used], "uv": uv[used], "idx": remap[idx]}

    eye = prim("Face", TEMPLATE_EYE_PRIM)
    Vt = tpl["V"].numpy()
    t_eye = Vt[np.unique(tpl["F"][tpl["part"] == 1])]
    s = (t_eye.max(0) - t_eye.min(0))[1] / (eye["pos"].max(0) - eye["pos"].min(0))[1]
    centre = eye["pos"].mean(0) - t_eye.mean(0) / s
    tree = cKDTree(Vt)
    out = {}
    for name, mesh, i in (("face", "Face", FACE_PRIM), ("mouth", "Face", MOUTH_PRIM), ("scalp", "Body", BODY_PRIMS[0]), ("back", "Body", BODY_PRIMS[1])):
        q = prim(mesh, i)
        q["pos"] = ((q["pos"] - centre) * s).astype(np.float32)
        d, j = tree.query(q["pos"])
        q["tidx"], q["match_max"] = j, float(d.max())
        out[name] = q
    return out


def deformed(q, V):
    """The primitive placed on the deformed head: template vertex positions through the match."""
    return V[q["tidx"]].astype(np.float32)


def vertex_normals(pos, idx):
    m = trimesh.Trimesh(pos, idx, process=False)
    return np.asarray(m.vertex_normals, np.float32)


def posed_depth(ctx, prims_pos, prims_idx, pose, W, H):
    """Camera-space depth (z, larger = closer) of the front-most surface of the posed head per portrait pixel."""
    import nvdiffrast.torch as dr
    P, T, off = [], [], 0
    for pos, idx in zip(prims_pos, prims_idx):
        xy, Vc = project_np(pos, pose)
        P.append(np.column_stack([xy, Vc[:, 2]]))
        T.append(idx + off)
        off += len(pos)
    P, T = np.concatenate(P).astype(np.float32), np.concatenate(T)
    zr = float(np.abs(P[:, 2]).max()) + 1e-3
    Pt = torch.tensor(P, device=dev)
    clip = torch.stack([Pt[:, 0] / W * 2 - 1, Pt[:, 1] / H * 2 - 1, -Pt[:, 2] / zr * 0.5, torch.ones_like(Pt[:, 0])], 1)[None]
    tri = torch.tensor(T, device=dev, dtype=torch.int32)
    rast, _ = dr.rasterize(ctx, clip, tri, resolution=[H, W])
    z, _ = dr.interpolate(Pt[None, :, 2:3].contiguous(), rast, tri)
    hit = rast[0, ..., 3] > 0
    depth = np.full((H, W), -np.inf, np.float32)
    depth[hit.cpu().numpy()] = z[0, ..., 0][hit].cpu().numpy()
    return depth


def texture_prim(ctx, q, pos, pose, img, ok_px, depth, size):
    """Project the portrait onto one primitive's UV chart. Returns the RGB texture (float, 0..1; unseen texels
    zero), the per-texel 3D points, the chart mask and the seen mask.
    """
    import nvdiffrast.torch as dr
    nrm = vertex_normals(pos, q["idx"])
    uv = torch.tensor(q["uv"], device=dev)
    clip = torch.stack([uv[:, 0] * 2 - 1, uv[:, 1] * 2 - 1, torch.zeros_like(uv[:, 0]), torch.ones_like(uv[:, 0])], 1)[None]
    tri = torch.tensor(q["idx"], device=dev, dtype=torch.int32)
    rast, _ = dr.rasterize(ctx, clip, tri, resolution=[size, size])
    attr = torch.tensor(np.concatenate([pos, nrm], 1), device=dev)
    a, _ = dr.interpolate(attr[None], rast, tri)
    chart = (rast[0, ..., 3] > 0).cpu().numpy()
    a = a[0].cpu().numpy()
    P3, N3 = a[..., :3], a[..., 3:]
    tex = np.zeros((size, size, 3), np.float32)
    seen = np.zeros((size, size), bool)
    ys, xs = np.nonzero(chart)
    ok_px = ndimage.binary_erosion(ok_px, iterations=GATE_ERODE)
    iy, ix = ndimage.distance_transform_edt(~ok_px, return_indices=True)[1]
    img = img[iy, ix]
    xy, Vc = project_np(P3[ys, xs], pose)
    _, Nc = project_np(N3[ys, xs], pose)
    H, W = depth.shape
    xi, yi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1), np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] <= W - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= H - 1)
    front = Vc[:, 2] >= depth[yi, xi] - DEPTH_TOL
    facing = Nc[:, 2] / np.maximum(np.linalg.norm(Nc, axis=1), 1e-6) > FACING_MIN
    good = inside & front & facing & ok_px[yi, xi]
    cols = np.stack([ndimage.map_coordinates(img[..., c], [xy[:, 1], xy[:, 0]], order=1, mode="nearest") for c in range(3)], 1)
    tex[ys[good], xs[good]] = cols[good]
    seen[ys[good], xs[good]] = True
    return tex, P3, chart, seen


def fill_unseen(tex, P3, chart, seen, base_rgb=None):
    """Fill the unseen texels: the mirrored point's colour (x -> -x) first, then a multi-scale
    normalised convolution of the known colours that fades to the base tone (default: the median
    seen colour) with distance. Returns the filled texture and a source map (0 none / outside the
    chart, 1 seen, 2 mirrored, 3 filled).
    """
    src = np.zeros(chart.shape, np.uint8)
    src[seen] = 1
    out = tex.copy()
    if seen.sum() > 50:
        ys, xs = np.nonzero(chart & ~seen)
        tree = cKDTree(P3[seen])
        cols = tex[seen]
        d, j = tree.query(P3[ys, xs] * np.array([-1.0, 1.0, 1.0], np.float32), distance_upper_bound=MIRROR_TOL)
        ok = np.isfinite(d)
        out[ys[ok], xs[ok]] = cols[j[ok]]
        src[ys[ok], xs[ok]] = 2
    known = src > 0
    base = np.asarray(base_rgb if base_rgb is not None else (np.median(out[known], 0) * 255 if known.sum() >= 50 else (240, 210, 190)), np.float32) / 255.0
    if known.sum() < 50:
        out[:] = base
        src[chart] = 3
        return out, src
    fill = np.zeros_like(out)
    got = np.zeros(known.shape, bool)
    seed = known & (np.linalg.norm(out - base, axis=-1) < SKINLIKE)
    km = seed.astype(np.float32)
    for sigma in (2, 4, 8, 16, 32, 64, 128):
        num = ndimage.gaussian_filter(out * km[..., None], (sigma, sigma, 0))
        den = ndimage.gaussian_filter(km, sigma)
        take = ~got & (den > 0.02)
        fill[take] = num[take] / den[take][..., None]
        got |= take
    fill[~got] = base
    dist = ndimage.distance_transform_edt(~known)
    w = np.clip((dist - 6.0) / 60.0, 0, 1)[..., None]
    out = np.where(known[..., None], out, fill * (1 - w) + base * w)
    src[chart & ~known] = 3
    return out.astype(np.float32), src


def mask_image(src):
    pal = np.array([[40, 40, 40], [80, 200, 80], [80, 140, 240], [230, 170, 60]], np.uint8)
    return Image.fromarray(pal[src])


def eye_model(stem, m3_dir, tpl, eye_dir):
    """Rebuild the eye primitives with their textures from the eye record (<eye_dir>/<stem>/eye.json). Returns
    (analysis, head vertices, primitives), or (None, None, None) when the record is not ok.
    """
    rec = json.loads((eye_dir / stem / "eye.json").read_text())
    if not rec.get("ok"):
        return None, None, None
    src_stem = rec["src"] if rec["src"] != stem else None
    A = G.analyse(stem, m3_dir, tpl, src_stem, None)
    V = np.load(eye_dir / stem / "eye_head.npz")["vertices"]
    A["V"] = V
    iris_image = Path(rec["iris_image"]) if rec.get("iris_image") else None
    if iris_image is not None and not iris_image.is_absolute():
        iris_image = ROOT / iris_image
    skin_z = G.skin_height(V, tpl)
    prims = []
    for side in ("xneg", "xpos"):
        p, _ = G.build_side(side, A, V, tpl, skin_z, iris_image)
        prims += p
    return A, V, prims


def render_sheet(stem, A, head, eye_prims, out_path, size=448):
    import nvdiffrast.torch as dr
    import render_vroid_portrait as R
    ctx = dr.RasterizeCudaContext()
    tpl = load_template()
    V, pose = A["V"], A["pose"]
    rims = np.concatenate([V[G.rim_loop(s)] for s in ("xneg", "xpos")])
    xy, _ = project_np(rims, pose)
    cx, cy = 0.5 * (xy[:, 0].min() + xy[:, 0].max()), 0.5 * (xy[:, 1].min() + xy[:, 1].max())
    S = max(64.0, 2.6 * (xy[:, 0].max() - xy[:, 0].min()), 4.5 * (xy[:, 1].max() - xy[:, 1].min()))
    cy += 0.12 * S
    src_img = Image.open(M0 / f"{stem}.png").convert("RGBA")
    base = Image.new("RGB", src_img.size, (255, 255, 255)); base.paste(src_img, (0, 0), src_img)
    pad = int(S)
    canvas = Image.new("RGB", (base.width + 2 * pad, base.height + 2 * pad), (255, 255, 255)); canvas.paste(base, (pad, pad))
    box = (int(cx - S / 2) + pad, int(cy - S / 2) + pad, int(cx + S / 2) + pad, int(cy + S / 2) + pad)
    draw_tile = canvas.crop(box).resize((size, size), Image.LANCZOS)
    s = float(pose["scale"]); tx, ty = float(pose["tx"]), float(pose["ty"])
    centre = np.array([(cx - tx) / s, -(cy - ty) / s, 0.0], np.float32)
    posed_tile = Image.fromarray(R.render(G.posed(head + eye_prims, pose), centre, S / (2 * s), 0.0, 0.0, size=size, style="flat", ctx=ctx))
    blend = Image.blend(draw_tile, posed_tile, 0.5)
    face_c = np.array([0.0, 0.5 * (float(tpl["eye_y"]) + float(tpl["chin_y"])), 0.2])
    tiles2 = []
    for yaw in (0.0, 30.0, 60.0, 90.0):
        use = eye_prims
        if yaw >= 75:
            Rm = R.view_rotation(yaw, 0.0).cpu().numpy()
            depth = {sd: float((Rm @ (V[G.rim_loop(sd)].mean(0) - face_c))[2]) for sd in ("xneg", "xpos")}
            far = min(depth, key=depth.get)
            use = [p for p in eye_prims if p.get("side") != far]
        tiles2.append(Image.fromarray(R.render(head + use, face_c, 0.62, yaw, size=size, style="flat", ctx=ctx)))
    gap = 8
    sheet = Image.new("RGB", (4 * size + 3 * gap, 2 * size + 3 * gap + 40), "white")
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate((draw_tile, posed_tile, blend)):
        sheet.paste(t, (i * (size + gap), 28))
    for i, t in enumerate(tiles2):
        sheet.paste(t, (i * (size + gap), size + 2 * gap + 40))
    d.text((4, 6), f"{stem}  skin from the drawing · row 1: drawing | textured head + eye model in the fitted pose | blend   · row 2: yaw 0 / 30 / 60 / 90", fill=(30, 30, 30))
    sheet.save(out_path, quality=92)


def export_glb(path, head, eye_prims):
    """Export the textured skin, the mouth and the eye parts as one glTF binary (trimesh; v flipped
    to trimesh's bottom-left UVs).
    """
    scene = trimesh.Scene()
    for q in head + eye_prims:
        tex = (q["tex"].cpu().numpy() * 255).astype(np.uint8)
        if tex.shape[0] <= 2:
            col = np.tile(tex[0, 0], (len(q["pos"]), 1))
            m = trimesh.Trimesh(q["pos"], q["idx"], vertex_colors=col, process=False)
        else:
            uv = np.column_stack([q["uv"][:, 0], 1.0 - q["uv"][:, 1]])
            mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex, "RGBA"), doubleSided=bool(q.get("double", False)))
            mat.alphaMode = {0: "OPAQUE", 1: "MASK", 2: "BLEND"}.get(int(q.get("blend", 0)), "OPAQUE")
            m = trimesh.Trimesh(q["pos"], q["idx"], visual=trimesh.visual.texture.TextureVisuals(uv=uv, material=mat), process=False)
        scene.add_geometry(m, node_name=f"{q.get('name', 'part')}_{q.get('side', '')}".strip("_"), geom_name=f"{q.get('name', 'part')}_{q.get('side', '')}".strip("_"))
    scene.export(path)


def run(stem, m3_dir, eye_dir, out_dir, tpl, size=1024, verbose=True, use_parts7=True):
    import nvdiffrast.torch as dr
    d = out_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    A, V, eye_prims = eye_model(stem, m3_dir, tpl, eye_dir)
    if A is None:
        print(f"{stem}: no eye model in {eye_dir}; run m4_eye_geo.py first", flush=True)
        return None
    pose, skin_rgb = A["pose"], A["skin_rgb"]
    vp = vrm_prims(tpl)
    parts = {k: deformed(q, V) for k, q in vp.items()}
    rgba = np.asarray(Image.open(M0 / f"{stem}.png").convert("RGBA"), np.float32) / 255.0
    img, alpha = rgba[..., :3], rgba[..., 3]
    p19p = M1 / f"{stem}_parse19.png"
    parts_p = M1 / f"{stem}_parts.png"
    parts7 = np.asarray(Image.open(parts_p)) if parts_p.exists() else None
    if p19p.exists():
        p19 = np.asarray(Image.open(p19p))
        ok_px = (alpha > 0.5) & np.isin(p19, KEEP19)
        if use_parts7 and parts7 is not None:
            ok_px &= np.isin(parts7, (3, 4, 5))
    else:
        ok_px = (alpha > 0.5) & np.isin(parts7, (3, 4, 5))
    ctx = dr.RasterizeCudaContext()
    H, W = alpha.shape
    depth = posed_depth(ctx, [parts[k] for k in ("face", "mouth", "scalp", "back")], [vp[k]["idx"] for k in ("face", "mouth", "scalp", "back")], pose, W, H)
    rec = {"stem": stem, "size": size, "match_max": {k: q["match_max"] for k, q in vp.items()}, "parts": {}}
    textures = {}
    for name, tsize in (("face", size), ("mouth", max(256, size // 4))):
        tex, P3, chart, seen = texture_prim(ctx, vp[name], parts[name], pose, img, ok_px, depth, tsize)
        filled, src = fill_unseen(tex, P3, chart, seen, MOUTH_RGB if name == "mouth" else None)
        textures[name] = Image.fromarray((np.clip(filled, 0, 1) * 255).astype(np.uint8)).convert("RGBA")
        textures[name].save(d / f"{'skin' if name == 'face' else name}.png")
        mask_image(src).save(d / f"{'skin' if name == 'face' else name}_mask.png")
        n_chart = int(chart.sum())
        rec["parts"][name] = {"chart_texels": n_chart, "seen": round(float(seen.sum()) / max(1, n_chart), 3),
                             "mirrored": round(float((src == 2).sum()) / max(1, n_chart), 3), "filled": round(float((src == 3).sum()) / max(1, n_chart), 3)}
    eye_prims = [p for p in eye_prims if p.get("name") != "brow"]
    head = [G.prim(parts["face"], vp["face"]["idx"], tex=textures["face"], uv=vp["face"]["uv"], name="skin"),
            G.prim(parts["mouth"], vp["mouth"]["idx"], tex=textures["mouth"], uv=vp["mouth"]["uv"], name="mouth"),
            G.prim(parts["scalp"], vp["scalp"]["idx"], colour=skin_rgb, name="scalp"),
            G.prim(parts["back"], vp["back"]["idx"], colour=skin_rgb, name="back")]
    render_sheet(stem, A, head, eye_prims, d / "skin_sheet.jpg")
    try:
        export_glb(d / "head.glb", head, eye_prims)
        rec["glb"] = str(d / "head.glb")
    except Exception as e:
        rec["glb_error"] = repr(e)
    (d / "skin.json").write_text(json.dumps(rec, indent=1))
    if verbose:
        f = rec["parts"]["face"]; m = rec["parts"]["mouth"]
        print(f"{stem}: face chart {f['chart_texels']} texels: seen {f['seen']:.0%} mirrored {f['mirrored']:.0%} filled {f['filled']:.0%}; "
              f"mouth seen {m['seen']:.0%}; vertex match max {max(rec['match_max'].values()):.2e}"
              + (f"; glb error {rec['glb_error']}" if "glb_error" in rec else ""), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--m3-dir", default=str(ROOT / "outputs" / "m3"))
    ap.add_argument("--eye-dir", default=str(ROOT / "outputs" / "m4geo_gpt_iris"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "m4skin"))
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--no-parts7", action="store_true", help="do not intersect the skin gate with the anime 7-class parser (BiSeNet parse only)")
    args = ap.parse_args()
    tpl = load_template()
    for s in args.stems:
        run(s, Path(args.m3_dir), Path(args.eye_dir), Path(args.out), tpl, args.size, use_parts7=not args.no_parts7)


if __name__ == "__main__":
    main()
