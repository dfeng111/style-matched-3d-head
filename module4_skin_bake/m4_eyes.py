"""The drawn eyes and brows as VRoid-style cards on the fitted head.

The base model's eye, lash and brow cards keep their topology and are placed per eye relative to
the fitted socket. Their textures are the portrait's own pixels: each texel's card point is
projected into the portrait through the fitted pose and the drawn eye is sampled there, its centre
moved onto the socket's (with --shrink-to-socket its opening mapped onto the socket hole); a
hidden or far eye is mirrored from the other one.

Usage:  python module4_skin_bake/m4_eyes.py [<stem> ...] [--m3-dir <dir>]
Writes: outputs/m4/<stem>/eye_*.png (textures), cards.npz, eyes.json, eyes_debug.jpg
"""
import argparse, io, json, math, struct, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import m3_eyes  # noqa: E402
from m3_fit_face import load_template, deform, project  # noqa: E402

VRM = ROOT / "third_party" / "vroid_base_female" / "Base_Female.vrm"
M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
OUT = ROOT / "outputs" / "m4"
CARDS = {"white": 1, "eyeline": 2, "eyelash": 3, "brow": 4, "iris": 5, "highlight": 6, "extra": 9}
TEMPLATE_EYE_PRIM = 6
DRAWN_SIZE = True
IRIS_DISC_FRAC = 0.72
FLIP = np.array([-1.0, 1.0, -1.0], np.float32)


def _glb(path):
    b = path.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    gl = json.loads(b[20:20 + n])
    off = 20 + n
    m = struct.unpack("<I", b[off:off + 4])[0]
    return gl, b[off + 8:off + 8 + m]


def _acc(gl, blob, i):
    a = gl["accessors"][i]
    v = gl["bufferViews"][a["bufferView"]]
    dt, sz = {5126: ("<f4", 4), 5123: ("<u2", 2), 5125: ("<u4", 4), 5121: ("u1", 1)}[a["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    data = blob[v["byteOffset"] + a.get("byteOffset", 0):][:a["count"] * nc * sz]
    return np.frombuffer(data, dtype=dt).reshape(a["count"], nc)


def load_cards(tpl):
    """The base model's eye cards in the template's canonical frame (solved from the eye surface the template
    already carries), with UVs, triangles, textures and material flags.
    """
    gl, blob = _glb(VRM)
    mesh = [m for m in gl["meshes"] if m.get("name", "").startswith("Face")][0]
    imgs = gl["images"]
    tex_src = [t.get("source") for t in gl["textures"]]

    def prim(i):
        p = mesh["primitives"][i]
        pos = _acc(gl, blob, p["attributes"]["POSITION"]).astype(np.float32) * FLIP
        uv = _acc(gl, blob, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
        idx = _acc(gl, blob, p["indices"]).astype(np.int64).reshape(-1, 3)
        used = np.unique(idx)
        remap = -np.ones(len(pos), np.int64)
        remap[used] = np.arange(len(used))
        mat = gl["materials"][p["material"]]
        bv = gl["bufferViews"][imgs[tex_src[mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]]["bufferView"]]
        tex = Image.open(io.BytesIO(blob[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]])).convert("RGBA")
        mp = {m.get("name"): m for m in gl["extensions"]["VRM"]["materialProperties"]}.get(mat["name"], {})
        return {"pos": pos[used], "uv": uv[used], "idx": remap[idx], "tex": tex, "name": mat["name"],
                "alpha": mat.get("alphaMode", "OPAQUE"), "queue": int(mp.get("renderQueue", 2000)),
                "double": int(mp.get("floatProperties", {}).get("_CullMode", 2)) == 0}

    eye = prim(TEMPLATE_EYE_PRIM)
    Vt = tpl["V"].numpy()
    part = tpl["part"]
    F = tpl["F"]
    t_eye = Vt[np.unique(F[part == 1])]
    s = (t_eye.max(0) - t_eye.min(0))[1] / (eye["pos"].max(0) - eye["pos"].min(0))[1]
    centre = eye["pos"].mean(0) - t_eye.mean(0) / s
    A = (eye["pos"] - centre) * s
    d = np.linalg.norm(A[:, None] - t_eye[None], axis=2)
    assert d.min(1).max() < 1e-3, f"eye surface does not match the template: {d.min(1).max()}"
    cards = {}
    for name, i in CARDS.items():
        c = prim(i)
        c["pos"] = ((c["pos"] - centre) * s).astype(np.float32)
        cards[name] = c
    return cards, {"centre": centre, "scale": float(s)}


def head_vertices(m3_dir, stem):
    """The vertices of the head the cards sit on: the vertex-level result when it exists (its sockets follow the
    drawn eye outline), else the joint-level fit.
    """
    p = m3_dir / stem / "refined.npz"
    if not p.exists():
        p = m3_dir / stem / "canonical.npz"
    return np.load(p, allow_pickle=True)["vertices"].astype(np.float32)


def rim_idx(tpl, side):
    """Socket rim vertex indices of a side; the template keys its rims by the sign of x (-1 / 1), this
    module names the sides xneg / xpos.
    """
    return tpl["rims"][-1 if side == "xneg" else 1].numpy()


def socket_frames(V, tpl):
    """The socket centre, half-width and half-height (canonical units) per side, from the rim
    vertices of a (deformed) head.
    """
    out = {}
    for side in ("xneg", "xpos"):
        R = V[rim_idx(tpl, side)]
        out[side] = {"c": R.mean(0), "hw": 0.5 * (R[:, 0].max() - R[:, 0].min()), "hh": 0.5 * (R[:, 1].max() - R[:, 1].min())}
    return out


def place_cards(cards, frames0, frames, iris_scale=(1.0, 1.0)):
    """Move each card's vertices with its eye: the side of a vertex is its x sign; it is re-expressed relative to
    the template socket (frames0) and placed relative to the fitted socket (frames), scaled by the socket size
    (the eye cards' depth offset is kept). The iris / highlight discs are scaled in addition by iris_scale.
    """
    placed = {}
    for name, c in cards.items():
        P = c["pos"].copy()
        for side in ("xneg", "xpos"):
            m = (P[:, 0] < 0) if side == "xneg" else (P[:, 0] >= 0)
            f0, f1 = frames0[side], frames[side]
            sx, sy = f1["hw"] / f0["hw"], f1["hh"] / f0["hh"]
            if name in ("iris", "highlight"):
                sx, sy = sx * iris_scale[0], sy * iris_scale[1]
            rel = P[m] - f0["c"]
            P[m] = f1["c"] + rel * np.array([sx, sy, 1.0], np.float32)
        q = dict(c)
        q["pos"] = P
        placed[name] = q
    return placed


def pose_tensors(params):
    pd = params["pose_deg"]
    return {"roll": torch.tensor(-math.radians(pd["roll"])), "yaw": torch.tensor(math.radians(pd["yaw"])),
            "pitch": torch.tensor(math.radians(pd["pitch"])), "scale": torch.tensor(float(params["scale_px_per_unit"])),
            "tx": torch.tensor(float(params["translation_px"][0])), "ty": torch.tensor(float(params["translation_px"][1]))}


def project_np(P, pose):
    xy, Vc = project(torch.tensor(np.asarray(P, np.float32)), pose)
    return xy.numpy(), Vc.numpy()


def ellipse_of(mask):
    """Centre, half-axes and tilt (radians) of a binary mask: the tilt from its second moments, the
    axes and centre from the 2nd / 98th percentiles of the pixels along the tilted axes. None for
    a mask of fewer than 20 pixels.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    c0 = np.array([xs.mean(), ys.mean()])
    cov = np.cov(np.stack([xs - c0[0], ys - c0[1]]))
    w, v = np.linalg.eigh(cov)
    tilt = math.atan2(v[1, 1], v[0, 1])
    ca, sa = math.cos(tilt), math.sin(tilt)
    u = (xs - c0[0]) * ca + (ys - c0[1]) * sa
    t = -(xs - c0[0]) * sa + (ys - c0[1]) * ca
    u0, u1 = np.percentile(u, [2, 98])
    t0, t1 = np.percentile(t, [2, 98])
    cu, ct = 0.5 * (u0 + u1), 0.5 * (t0 + t1)
    c = c0 + np.array([cu * ca - ct * sa, cu * sa + ct * ca])
    return {"c": c, "a": max(1.0, 0.5 * (u1 - u0)), "b": max(1.0, 0.5 * (t1 - t0)), "tilt": tilt, "n": int(len(xs))}


def drawn_eyes(stem, rgb, labels, p19, f):
    """The opening (sclera + iris: the eye blob without its dark line pixels), the iris mask and the blob of
    every detected eye (sorted left to right in the image), from M1's 7-class parts and the 19-class parse.
    """
    eyes = sorted(f["eyes"], key=lambda e: e["center"][0])
    face_h = max(1.0, f["chin"][1] - f["forehead"][1]) if f.get("chin") and f.get("forehead") else 200.0
    blobs = m3_eyes.eye_blobs(labels, eyes, face_h)
    out = []
    for e, b in zip(eyes, blobs):
        if b is None:
            out.append(None)
            continue
        mask = b["mask"]
        opening = m3_eyes.opening_mask(rgb, mask)
        im = np.zeros_like(mask)
        sub = rgb[opening].astype(np.float32) / 255.0
        Ys = sub @ np.array([0.299, 0.587, 0.114])
        sat = sub.max(1) - sub.min(1)
        im[opening] = ~((Ys > 0.82) & (sat < 0.14))
        im = ndimage.binary_closing(im, iterations=2)
        im = ndimage.binary_fill_holes(im)
        lab, n = ndimage.label(im)
        if n > 1:
            sizes = ndimage.sum(im, lab, range(1, n + 1))
            im = lab == (1 + int(np.argmax(sizes)))
        im = ndimage.binary_erosion(im, iterations=1)
        hair = (p19 == 17) if p19 is not None else np.zeros_like(mask)
        x0, y0, x1, y1 = [int(v) for v in e["box"]]
        box_hair = float(hair[y0:y1, x0:x1].mean()) if (y1 > y0 and x1 > x0) else 0.0
        out.append({"box": e["box"], "centre": np.array(e["center"]), "blob": mask, "opening": opening, "iris": im,
                    "ellipse": ellipse_of(opening), "hair_frac": box_hair, "ok": bool(b.get("ok", True)) and ellipse_of(opening) is not None})
    return out


def affine_from_ellipses(src, dst):
    """2x3 affine mapping the src ellipse (drawn opening, crop px) onto the dst ellipse (projected socket)."""
    def frame(e):
        ca, sa = math.cos(e["tilt"]), math.sin(e["tilt"])
        R = np.array([[ca, -sa], [sa, ca]])
        return R @ np.diag([e["a"], e["b"]]), e["c"]
    Ms, cs = frame(src)
    Md, cd = frame(dst)
    A = Md @ np.linalg.inv(Ms)
    return A, cd - A @ cs


def rasterize_uv(card, size, pose, affine_inv):
    """The crop pixel to sample for every texel of a card (through the card's 3D point, the fitted pose
    and the inverse eye affine). Returns the float (H, W, 2) sample coordinates, a coverage mask and
    the card points' own projections.
    """
    W, H = size
    uv, idx = card["uv"], card["idx"]
    xy, _ = project_np(card["pos"], pose)
    sample = np.full((H, W, 2), np.nan, np.float32)
    cover = np.zeros((H, W), bool)
    us, vs = uv[:, 0] * W, (1.0 - uv[:, 1]) * H if False else uv[:, 1] * H
    for t in idx:
        pu, pv = us[t], vs[t]
        x0, x1 = int(max(0, np.floor(pu.min()))), int(min(W - 1, np.ceil(pu.max())))
        y0, y1 = int(max(0, np.floor(pv.min()))), int(min(H - 1, np.ceil(pv.max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (pu[1] - pu[0]) * (pv[2] - pv[0]) - (pv[1] - pv[0]) * (pu[2] - pu[0])
        if abs(d) < 1e-9:
            continue
        l1 = ((pu[1] - gx) * (pv[2] - gy) - (pv[1] - gy) * (pu[2] - gx)) / d
        l2 = ((pu[2] - gx) * (pv[0] - gy) - (pv[2] - gy) * (pu[0] - gx)) / d
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        if not inside.any():
            continue
        P = l1[..., None] * xy[t[0]] + l2[..., None] * xy[t[1]] + l3[..., None] * xy[t[2]]
        sel = inside
        block = sample[y0:y1 + 1, x0:x1 + 1]
        block[sel] = P[sel]
        cover[y0:y1 + 1, x0:x1 + 1] |= sel
    praw = sample.copy()
    A, b = affine_inv
    flat = sample.reshape(-1, 2)
    ok = np.isfinite(flat[:, 0])
    flat[ok] = flat[ok] @ A.T + b
    return sample, cover, praw


def sample_image(img, coords):
    """Bilinear sample of an (H, W, C) float image at (..., 2) float pixel coordinates; NaN -> 0."""
    H, W = img.shape[:2]
    x, y = coords[..., 0], coords[..., 1]
    ok = np.isfinite(x) & np.isfinite(y)
    x = np.where(ok, x, 0.0) - 0.5
    y = np.where(ok, y, 0.0) - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    out = np.zeros(coords.shape[:-1] + (img.shape[2],), np.float32)
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            xi, yi = np.clip(x0 + dx, 0, W - 1), np.clip(y0 + dy, 0, H - 1)
            out += (wx * wy)[..., None] * img[yi, xi]
    out[~ok] = 0.0
    return out


def line_alpha(rgb, skin_rgb, opening, band_px):
    """Soft alpha of the line work around an eye: darkness relative to the skin tone, within a band around the
    opening, excluding the opening itself. Returns (H, W) in [0, 1].
    """
    Y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114]) / 255.0
    Ys = float(np.array(skin_rgb) @ np.array([0.299, 0.587, 0.114]) / 255.0)
    a = np.clip((Ys - 0.10 - Y) / 0.22, 0.0, 1.0)
    band = ndimage.binary_dilation(opening, iterations=band_px) & ~ndimage.binary_erosion(opening, iterations=1)
    return a * band


def build_textures(stem, params, V, tpl, cards, placed, eyes_drawn, rgb, p19, skin_rgb, mirror_from=None):
    """Build the textures of the placed cards from the portrait; an unusable or far eye
    is mirrored from the other one.
    Returns ({card name: RGBA uint8 texture}, info), or (None, info) when no eye is usable.
    """
    pose = pose_tensors(params)
    frames = socket_frames(V, tpl)
    H, W = rgb.shape[:2]
    rgbf = rgb.astype(np.float32) / 255.0
    sides = socket_sides(V, tpl, pose, (H, W))
    use = {"xneg": eyes_drawn[0] if len(eyes_drawn) > 0 else None, "xpos": eyes_drawn[1] if len(eyes_drawn) > 1 else None}
    if len(eyes_drawn) == 1:
        use = {"xneg": eyes_drawn[0], "xpos": None}
    good = {s: (e is not None and e["ok"] and e["hair_frac"] < 0.35) for s, e in use.items()}
    yaw = params["pose_deg"]["yaw"]
    if good["xneg"] and good["xpos"] and abs(yaw) > 12:
        far = "xpos" if yaw > 0 else "xneg"
        good[far] = False
    source = {s: (s if good[s] else ("xpos" if s == "xneg" else "xneg")) for s in good}
    if not any(good.values()):
        return None, {"reason": "no usable eye"}
    textures = {}
    info = {"source": source, "good": good, "yaw": yaw}
    for name, card in placed.items():
        tex0 = np.asarray(card["tex"]).astype(np.float32) / 255.0
        Ht, Wt = tex0.shape[:2]
        out = np.zeros_like(tex0)
        for side in ("xneg", "xpos"):
            src = source[side]
            e = use[src]
            sub = dict(card)
            m = (card["pos"][:, 0] < 0) if side == "xneg" else (card["pos"][:, 0] >= 0)
            keep = m[card["idx"]].all(1)
            sub["idx"] = card["idx"][keep]
            src_ell = e["ellipse"] if side == src else _mirror_ellipse(e["ellipse"], W)
            if DRAWN_SIZE:
                A, b = np.eye(2), sides[side]["socket_ellipse"]["c"] - src_ell["c"]
            else:
                A, b = affine_from_ellipses(src_ell, sides[side]["socket_ellipse"])
            if name == "brow":
                bm = _layer_masks("brow", e, rgb, p19, skin_rgb, None) > 0.5
                if bm.sum() >= 20:
                    ys_b, xs_b = np.nonzero(bm)
                    bc = np.array([xs_b.mean(), ys_b.mean()])
                    if side != src:
                        bc[0] = W - bc[0]
                    card_xy, _ = project_np(card["pos"][m], pose)
                    b = card_xy.mean(0) - A @ bc
            Ainv = np.linalg.inv(A)
            binv = -Ainv @ b
            coords, cover, praw = rasterize_uv(sub, (Wt, Ht), pose, (Ainv, binv))
            if side != src:
                coords = coords.copy()
                coords[..., 0] = W - coords[..., 0]
            col = sample_image(rgbf, coords)
            masks = _layer_masks(name, e, rgb, p19, skin_rgb, W if side != src else None)
            a = sample_image(masks[..., None], coords)[..., 0]
            if name == "eyeline" and DRAWN_SIZE:
                op = sample_image(e["opening"].astype(np.float32)[..., None], coords)[..., 0]
                hole = sample_image(sides[side]["socket_mask"].astype(np.float32)[..., None], praw)[..., 0]
                a = np.maximum(a, op * (1.0 - hole))
            layer = np.concatenate([col, a[..., None]], -1)
            if name == "white":
                scl = _sclera_colour(rgb, e)
                fill = np.ones_like(layer)
                fill[..., :3] = scl / 255.0
                sm = sample_image((e["opening"] & ~ndimage.binary_dilation(e["iris"], iterations=2)).astype(np.float32)[..., None], coords)[..., 0]
                layer = fill.copy()
                layer[..., :3] = sm[..., None] * col + (1 - sm[..., None]) * (scl / 255.0)
                layer[..., 3] = 1.0
            out[cover] = layer[cover]
        textures[name] = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    textures["highlight"][..., 3] = 0
    textures["extra"][..., 3] = 0
    return textures, info


def _mirror_ellipse(e, W):
    return {"c": np.array([W - e["c"][0], e["c"][1]]), "a": e["a"], "b": e["b"], "tilt": -e["tilt"], "n": e["n"]}


def _convex_hull(pts):
    from scipy.spatial import ConvexHull
    return ConvexHull(pts).vertices


def _sclera_colour(rgb, e):
    """The sclera's own colour: the median of the brightest quarter of the non-iris opening
    pixels (the rest is lid shadow).
    """
    m = e["opening"] & ~ndimage.binary_dilation(e["iris"], iterations=2)
    if m.sum() < 10:
        return np.array([245, 245, 245], np.float32)
    px = rgb[m].astype(np.float32)
    Y = px @ np.array([0.299, 0.587, 0.114])
    top = px[Y >= np.percentile(Y, 75)]
    return np.median(top, 0)


def _layer_masks(name, e, rgb, p19, skin_rgb, mirror_w):
    """The portrait mask (float) that becomes a layer's alpha."""
    H, W = rgb.shape[:2]
    if name == "iris":
        m = ndimage.binary_dilation(e["iris"], iterations=1).astype(np.float32)
        return ndimage.gaussian_filter(m, 1.0)
    if name == "white":
        return e["opening"].astype(np.float32)
    if name in ("eyeline", "eyelash"):
        band = int(max(6, 0.6 * e["ellipse"]["b"]))
        a = line_alpha(rgb, skin_rgb, e["opening"], band)
        if p19 is not None:
            a[((p19 == 17) | (p19 == 2) | (p19 == 3)) & ~e["blob"]] = 0
            a[p19 == 6] = 0
        if name == "eyelash":
            return np.zeros((H, W), np.float32)
        return a
    if name == "brow":
        if p19 is None:
            return np.zeros((H, W), np.float32)
        side_m = (p19 == 2) | (p19 == 3)
        x0, y0, x1, y1 = [int(v) for v in e["box"]]
        cx = 0.5 * (x0 + x1)
        cols = np.arange(W)[None, :]
        near = np.abs(cols - cx) < 1.3 * (x1 - x0)
        m = side_m & near & (np.arange(H)[:, None] < y0 + 0.2 * (y1 - y0))
        m = ndimage.binary_dilation(m, iterations=2).astype(np.float32)
        return ndimage.gaussian_filter(m, 1.0)
    return np.zeros((H, W), np.float32)


def run(stem, m3_dir, out_dir, tpl, cards, frames0, verbose=True):
    params = json.loads((m3_dir / stem / "params.json").read_text())
    V = head_vertices(m3_dir, stem)
    rgba = Image.open(M0 / f"{stem}.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    rgb = np.asarray(img)
    labels = np.asarray(Image.open(M1 / f"{stem}_parts.png"))
    p19p = M1 / f"{stem}_parse19.png"
    p19 = np.asarray(Image.open(p19p)) if p19p.exists() else None
    f = json.loads((M1 / f"{stem}.json").read_text())
    skin_rgb = np.median(rgb[p19 == 1], 0) if p19 is not None and (p19 == 1).sum() > 100 else np.array(m3_eyes.SKIN_RGB)
    eyes = [e for e in drawn_eyes(stem, rgb, labels, p19, f) if e is not None and e["ellipse"] is not None]
    frames = socket_frames(V, tpl)
    spec = params.get("iris", m3_eyes.DEFAULT_SPEC)
    d = out_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    sides = socket_sides(V, tpl, pose_tensors(params), rgb.shape[:2])
    if any(s["socket_ellipse"] is None for s in sides.values()):
        (d / "eyes.json").write_text(json.dumps({"stem": stem, "ok": False, "reason": "socket not visible"}, indent=1))
        if verbose:
            print(f"{stem}: socket not visible", flush=True)
        return None
    if DRAWN_SIZE:
        need = [1.0]
        for e, side in zip(eyes, ("xneg", "xpos")):
            ys_i, xs_i = np.nonzero(e["iris"])
            if len(xs_i) > 20:
                disc_a = IRIS_DISC_FRAC * sides[side]["socket_ellipse"]["a"]
                disc_b = IRIS_DISC_FRAC * sides[side]["socket_ellipse"]["b"]
                need.append(0.5 * (np.percentile(xs_i, 98) - np.percentile(xs_i, 2)) / max(1.0, disc_a))
                need.append(0.5 * (np.percentile(ys_i, 98) - np.percentile(ys_i, 2)) / max(1.0, disc_b))
        s_iris = float(min(2.0, max(need)))
        iris_scale = (s_iris, s_iris)
    else:
        iris_scale = (max(0.5, min(1.3, spec["iris_fx"] / 0.78)), max(0.5, min(1.3, spec["iris_fy"] / 0.78)))
    placed = place_cards(cards, frames0, frames, iris_scale)
    textures, info = build_textures(stem, params, V, tpl, cards, placed, eyes, rgb, p19, skin_rgb)
    if eyes:
        debug_sheet(stem, rgb, eyes, sides, info, d / "eyes_debug.jpg")
    if textures is None:
        (d / "eyes.json").write_text(json.dumps({"stem": stem, "ok": False, **info}, indent=1))
        if verbose:
            print(f"{stem}: no usable eye", flush=True)
        return None
    for name, t in textures.items():
        Image.fromarray(t).save(d / f"eye_{name}.png")
    np.savez(d / "cards.npz", **{f"{n}_pos": c["pos"] for n, c in placed.items()},
             **{f"{n}_uv": c["uv"] for n, c in placed.items()}, **{f"{n}_idx": c["idx"] for n, c in placed.items()})
    rec = {"stem": stem, "ok": True, "skin_rgb": [int(v) for v in skin_rgb], "iris_scale": [round(v, 3) for v in iris_scale],
           "eyes": [{"box": e["box"], "ok": e["ok"], "hair_frac": round(e["hair_frac"], 3), "opening_px": int(e["opening"].sum()),
                     "iris_px": int(e["iris"].sum()), "ellipse": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in e["ellipse"].items()}}
                    for e in eyes],
           "sockets_px": {s: {"a": round(sides[s]["socket_ellipse"]["a"], 1), "b": round(sides[s]["socket_ellipse"]["b"], 1)} for s in ("xneg", "xpos")},
           **{k: (v if not isinstance(v, dict) else {kk: (bool(vv) if isinstance(vv, (bool, np.bool_)) else vv) for kk, vv in v.items()}) for k, v in info.items()}}
    (d / "eyes.json").write_text(json.dumps(rec, indent=1))
    if verbose:
        print(f"{stem}: eyes {len(eyes)} ok {info['good']} source {info['source']} iris scale {iris_scale} skin {rec['skin_rgb']}", flush=True)
    return rec


def _socket_mask(V, tpl, pose, shape, side):
    from PIL import ImageDraw
    rim_xy, _ = project_np(V[rim_idx(tpl, side)], pose)
    pm = Image.new("L", (shape[1], shape[0]), 0)
    hull = rim_xy[_convex_hull(rim_xy)]
    ImageDraw.Draw(pm).polygon([tuple(p) for p in hull], fill=255)
    return np.asarray(pm) > 0


def socket_sides(V, tpl, pose, shape):
    """The projected socket rim (crop px), its filled mask and the mask's ellipse, per side."""
    sides = {}
    for side in ("xneg", "xpos"):
        rim_xy, _ = project_np(V[rim_idx(tpl, side)], pose)
        mask = _socket_mask(V, tpl, pose, shape, side)
        sides[side] = {"socket_xy": rim_xy, "socket_ellipse": ellipse_of(mask), "socket_mask": mask}
    return sides


def debug_sheet(stem, rgb, eyes, sides, info, path, pad=1.2):
    """Save the crop around the eyes with the blob (blue), the opening (green), the iris (red), the opening's
    ellipse (yellow), the projected socket rim (white) and its ellipse (cyan).
    """
    from PIL import ImageDraw
    img = Image.fromarray(rgb).convert("RGB")
    ov = np.array(img).astype(np.float32)
    for e in eyes:
        ov[e["blob"]] = 0.5 * ov[e["blob"]] + 0.5 * np.array([60, 90, 255])
        ov[e["opening"]] = 0.5 * ov[e["opening"]] + 0.5 * np.array([60, 220, 60])
        ov[e["iris"]] = 0.5 * ov[e["iris"]] + 0.5 * np.array([240, 40, 40])
    img = Image.fromarray(ov.astype(np.uint8))
    d = ImageDraw.Draw(img)

    def ell(e, col):
        if e is None:
            return
        t = np.linspace(0, 2 * np.pi, 72)
        ca, sa = math.cos(e["tilt"]), math.sin(e["tilt"])
        x = e["c"][0] + e["a"] * np.cos(t) * ca - e["b"] * np.sin(t) * sa
        y = e["c"][1] + e["a"] * np.cos(t) * sa + e["b"] * np.sin(t) * ca
        d.line(list(zip(x, y)) + [(x[0], y[0])], fill=col, width=2)
    for e in eyes:
        ell(e["ellipse"], (255, 230, 0))
    for side, s in sides.items():
        hull = s["socket_xy"][_convex_hull(s["socket_xy"])]
        d.polygon([tuple(p) for p in hull], outline=(255, 255, 255))
        ell(s["socket_ellipse"], (0, 230, 230))
    boxes = [e["box"] for e in eyes] + [[s["socket_xy"][:, 0].min(), s["socket_xy"][:, 1].min(), s["socket_xy"][:, 0].max(), s["socket_xy"][:, 1].max()] for s in sides.values()]
    x0 = min(b[0] for b in boxes); x1 = max(b[2] for b in boxes); y0 = min(b[1] for b in boxes); y1 = max(b[3] for b in boxes)
    cx, cy, s = 0.5 * (x0 + x1), 0.5 * (y0 + y1), pad * max(x1 - x0, 2.2 * (y1 - y0))
    crop = img.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((900, 900), Image.LANCZOS)
    dd = ImageDraw.Draw(crop)
    dd.text((6, 6), f"{stem}  source {info.get('source')}  good {info.get('good')}  yaw {info.get('yaw')}", fill=(255, 255, 255))
    crop.save(path, quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--m3-dir", default=str(ROOT / "outputs" / "m3"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shrink-to-socket", action="store_true", help="shrink the drawn opening onto the socket hole (default: the eye at its drawn "
                                                                    "size with a sclera band)")
    args = ap.parse_args()
    global DRAWN_SIZE
    DRAWN_SIZE = not args.shrink_to_socket
    tpl = load_template()
    cards, frame = load_cards(tpl)
    frames0 = socket_frames(tpl["V"].numpy(), tpl)
    m3_dir, out_dir = Path(args.m3_dir), Path(args.out)
    stems = args.stems or sorted(p.name for p in m3_dir.iterdir() if (p / "canonical.npz").exists())
    for s in stems:
        run(s, m3_dir, out_dir, tpl, cards, frames0)


if __name__ == "__main__":
    main()
