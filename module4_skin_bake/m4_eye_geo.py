"""M4: the drawn eye is analysed (opening, iris ellipse, pupil, highlights, colours, lid line, lashes, brow) and
rebuilt on the fitted head as geometry with generated textures.

The model: regularised socket rims, a flattened eyeball, an iris disc, highlight ellipses, a lid band, lash
fins and a brow ribbon. A hidden or far eye takes the other eye's analysis mirrored; sizes are averaged over
both visible eyes; gaze and highlight positions are shared, not mirrored.

Usage: python module4_skin_bake/m4_eye_geo.py <stem> [--m3-dir <dir>] [--src-stem <stem>] [--iris-image <png>]
Writes outputs/m4geo/<stem>/: eye.json, eye_head.npz, eye_prims.npz, iris_*.png, eye_sheet.jpg
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import m3_eyes  # noqa: E402
from m3_fit_face import load_template  # noqa: E402
from m4_eyes import head_vertices, pose_tensors, project_np, drawn_eyes, line_alpha, _sclera_colour  # noqa: E402

TPL = ROOT / "outputs" / "template" / "head.npz"
M0, M1 = ROOT / "outputs" / "m0", ROOT / "outputs" / "m1"
OUT = ROOT / "outputs" / "m4geo"
LUM = np.array([0.299, 0.587, 0.114], np.float32)
N_LASH = 24
LASH_THETAS = np.linspace(0, math.pi, N_LASH)


def rim_loop(side):
    """The socket rim vertex indices in loop order (walk the template's rim edges)."""
    t = np.load(TPL, allow_pickle=True)
    r, e = t[f"eye_rim_{side}"], t[f"eye_rim_edges_{side}"]
    adj = {}
    for a, b in e:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    start, prev, cur, loop = int(r[0]), None, int(r[0]), [int(r[0])]
    for _ in range(len(r)):
        nxt = [n for n in adj[cur] if n != prev]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        if cur == start:
            break
        loop.append(cur)
    return np.array(loop)


def iris_core(rgb, opening, iris):
    """The iris proper: the saturated part of the opening (shadowed sclera and lid shading are unsaturated) plus
    the dark pixels within its columns, closed and filled (the pupil and the highlights are inside), largest
    component, 1 px erosion; falls back to the given iris mask (grey irises).
    """
    f = rgb.astype(np.float32) / 255.0
    sat = f.max(-1) - f.min(-1)
    Y = f @ LUM
    if opening.sum() < 20:
        return iris
    s90 = float(np.percentile(sat[opening], 90))
    core = opening & (sat >= max(0.10, 0.45 * s90)) & (Y > 0.18)
    core = ndimage.binary_fill_holes(ndimage.binary_closing(core, iterations=2))
    lab, n = ndimage.label(core)
    if n > 1:
        core = lab == (1 + int(np.argmax(ndimage.sum(core, lab, range(1, n + 1)))))
    if core.sum() < 20:
        return iris
    xs = np.nonzero(core.any(0))[0]
    x0, x1 = xs.min(), xs.max()
    cols = np.arange(opening.shape[1])[None, :]
    dark = opening & (Y <= 0.45) & (cols >= x0 - 0.1 * (x1 - x0)) & (cols <= x1 + 0.1 * (x1 - x0))
    core = ndimage.binary_fill_holes(ndimage.binary_closing(core | dark, iterations=2))
    lab, n = ndimage.label(core)
    if n > 1:
        core = lab == (1 + int(np.argmax(ndimage.sum(core, lab, range(1, n + 1)))))
    core = ndimage.binary_erosion(core, iterations=1)
    return core if core.sum() >= 20 else iris


def iris_ellipse(ir, aspect=1.2):
    """The full iris ellipse (cx, cy, rx, ry; image pixels, y down) from the visible (lid-cut) iris mask. The
    widest row gives the diameter and cx; when it is interior to the visible band it is the centre row and ry
    is fitted to the width profile, else ry = aspect * rx and cy follows from the rows of the visible arc.
    """
    rows = np.nonzero(ir.any(1))[0]
    if len(rows) < 4:
        return None
    xmin = np.array([np.nonzero(ir[y])[0].min() for y in rows], np.float32)
    xmax = np.array([np.nonzero(ir[y])[0].max() for y in rows], np.float32)
    w = xmax - xmin + 1
    ws = np.convolve(w, np.ones(3) / 3, mode="same") if len(w) >= 3 else w
    ws[0], ws[-1] = w[0], w[-1]
    wmax = float(ws.max())
    wide = ws >= 0.92 * wmax
    k = int(np.argmax(ws))
    cx = float(np.mean((0.5 * (xmin + xmax))[wide]))
    rx = 0.5 * wmax
    g = np.clip(1 - (ws / wmax) ** 2, 0, None)
    interior = 2 <= k <= len(rows) - 3 and not (wide[0] or wide[-1])
    if interior:
        cy = float(rows[wide].mean())
        use = (g > 0.04) & (g < 0.97)
        if use.sum() >= 4:
            d2 = (rows[use] - cy) ** 2
            ry = math.sqrt(max(1e-6, float((d2 * g[use]).sum() / max(1e-6, (g[use] ** 2).sum()))))
            ry = float(np.clip(ry, 0.9 * rx, 1.6 * rx))
        else:
            ry = aspect * rx
    else:
        ry = aspect * rx
        m = len(rows)
        if k < m / 2:
            far = slice(int(0.6 * m), m)
            est = rows[far] - ry * np.sqrt(np.clip(1 - (ws[far] / wmax) ** 2, 0, 1))
        else:
            far = slice(0, max(1, int(0.4 * m)))
            est = rows[far] + ry * np.sqrt(np.clip(1 - (ws[far] / wmax) ** 2, 0, 1))
        cy = float(np.median(est))
        cy = float(np.clip(cy, rows[k] - 0.5 * ry, rows[k] + 0.5 * ry))
    return {"cx": cx, "cy": float(cy), "rx": float(rx), "ry": float(ry), "y_vis": [int(rows.min()), int(rows.max())],
            "interior": bool(interior)}


def analyse_eye(e, rgb, p19, skin_rgb, M, mirrored):
    """One drawn eye -> description in canonical units relative to the opening centre, in the in-plane
    frame (u toward +x, v up) of the socket it serves. M (2x2, pixels per canonical unit) projects
    that frame through the fitted pose, so sizes are frontal ones; mirrored flips the tilt, lashes and
    brow, not the gaze and highlights.
    """
    op, ir, oe = e["opening"], e["iris"], e["ellipse"]
    sgn = -1.0 if mirrored else 1.0
    H, W = rgb.shape[:2]
    rgbf = rgb.astype(np.float32) / 255.0
    Y = rgbf @ LUM
    cxo, cyo = float(oe["c"][0]), float(oe["c"][1])
    Minv = np.linalg.inv(M)
    M2 = np.array([[M[0, 0] ** 2, M[0, 1] ** 2], [M[1, 0] ** 2, M[1, 1] ** 2]])
    unit_v = float(np.linalg.norm(M[:, 1]))

    def vec(dx, dy):
        return Minv @ np.array([dx, dy], np.float64)

    def size(wx, wy):
        r2 = np.linalg.solve(M2, np.array([wx ** 2, wy ** 2], np.float64))
        return float(np.sqrt(max(r2[0], 1e-8))), float(np.sqrt(max(r2[1], 1e-8)))

    ys_o, xs_o = np.nonzero(op)
    ox0, ox1 = np.percentile(xs_o, [2, 98]); oy0, oy1 = np.percentile(ys_o, [2, 98])
    oa, ob = size(0.5 * (ox1 - ox0), 0.5 * (oy1 - oy0))
    tilt_img = ((oe["tilt"] + math.pi / 2) % math.pi) - math.pi / 2
    tv = Minv @ np.array([math.cos(tilt_img), math.sin(tilt_img)])
    tilt = math.atan2(tv[1], tv[0])
    tilt = ((tilt + math.pi / 2) % math.pi) - math.pi / 2
    out = {"opening_a": oa, "opening_b": ob, "opening_tilt": sgn * tilt,
           "opening_area_px": int(op.sum()), "mirrored": bool(mirrored), "foreshorten": [float(abs(M[0, 0])), float(abs(M[1, 1]))]}
    core = iris_core(rgb, op, ir)
    sat_all = rgbf.max(-1) - rgbf.min(-1)
    bright = op & (Y > 0.82) & (sat_all < 0.28)
    hl_mask = np.zeros_like(op)
    yy_, xx_ = np.mgrid[0:H, 0:W]
    fe = iris_ellipse(core) if core.sum() >= 20 else None
    if fe is not None:
        ell = (((xx_ - fe["cx"]) / fe["rx"]) ** 2 + ((yy_ - fe["cy"]) / fe["ry"]) ** 2) <= 1.0
        lab, n = ndimage.label(bright)
        for k in range(1, n + 1):
            blob = lab == k
            if 6 <= blob.sum() < 0.25 * core.sum() and (blob & ell).sum() >= 0.6 * blob.sum():
                hl_mask |= blob
        core = ndimage.binary_fill_holes(core | hl_mask)
        fe = iris_ellipse(core) if core.sum() >= 20 else fe
    ir = core
    dbg = {"core": core, "hl": hl_mask, "pupil": None, "shadow": None, "fe": fe}
    if fe is not None:
        cx, cy, rx, ry = fe["cx"], fe["cy"], fe["rx"], fe["ry"]
        irx_c, iry_c = size(rx, ry)
        ioff = vec(cx - cxo, cy - cyo)
        out.update({"iris_rx": irx_c, "iris_ry": iry_c, "iris_dx": float(ioff[0]), "iris_dy": float(ioff[1]),
                    "iris_visible_rows": fe["y_vis"], "iris_centre_visible": fe["interior"]})
        inside = (((xx_ - cx) / rx) ** 2 + ((yy_ - cy) / ry) ** 2) <= 1.0
        ir = (op & inside) | core
        ys, xs = np.nonzero(ir)
        px, yi = rgbf[ir], Y[ir]
        hl = hl_mask[ir]
        y_med = float(np.median(yi[~hl])) if (~hl).sum() > 5 else 0.5
        dark = (yi < max(0.28, 0.62 * y_med)) & ~hl
        dm = np.zeros_like(ir); dm[ys, xs] = dark
        lab, n = ndimage.label(dm)
        pupil, shadow = np.zeros_like(ir), np.zeros_like(ir)
        if n:
            comps = []
            for k in range(1, n + 1):
                yy, xx = np.nonzero(lab == k)
                if len(xx) < 8:
                    continue
                d = math.hypot((xx.mean() - cx) / rx, (yy.mean() - cy) / ry)
                is_shadow = (yy.min() <= fe["y_vis"][0] + 0.15 * (fe["y_vis"][1] - fe["y_vis"][0])) and ((yy.mean() - cy) / ry < -0.25)
                comps.append({"k": k, "d": d, "n": len(xx), "shadow": is_shadow})
            for c in comps:
                if c["shadow"]:
                    shadow |= lab == c["k"]
            pup = [c for c in comps if not c["shadow"] and c["d"] < 0.6]
            rest = [c for c in comps if not c["shadow"]]
            if pup:
                pupil = lab == min(pup, key=lambda c: c["d"])["k"]
            elif rest:
                pupil = lab == max(rest, key=lambda c: c["n"])["k"]
            elif shadow.sum() > 20:
                ysh = Y[shadow]
                core_d = shadow & (Y < 0.6 * float(np.median(ysh)))
                lab2, n2 = ndimage.label(core_d)
                best = None
                for k in range(1, n2 + 1):
                    yy, xx = np.nonzero(lab2 == k)
                    if len(xx) < 8:
                        continue
                    d = math.hypot((xx.mean() - cx) / rx, (yy.mean() - cy) / ry)
                    if best is None or d < best[0]:
                        best = (d, k)
                if best is not None:
                    pupil = lab2 == best[1]
        dbg["pupil"], dbg["shadow"] = pupil, shadow
        body = ir & ~pupil & ~hl_mask
        if body.sum() < 10:
            body = ir.copy()
        bp = rgbf[body]
        bs = bp.max(1) - bp.min(1)
        vivid = bp[bs >= np.percentile(bs, 50)] if len(bp) > 10 else bp
        out["iris_rgb"] = [int(v) for v in np.median(vivid, 0) * 255]
        rows_b = np.nonzero(body)[0]
        topm, botm = rows_b < cy - ry / 3, rows_b > cy + ry / 3
        out["iris_top_rgb"] = [int(v) for v in np.median(bp[topm], 0) * 255] if topm.sum() > 5 else out["iris_rgb"]
        if shadow.sum() > 5:
            out["iris_top_rgb"] = [int(v) for v in np.median(rgbf[shadow], 0) * 255]
            out["shadow_frac"] = float(shadow.sum() / max(1, ir.sum()))
            sy = np.nonzero(shadow)[0]
            out["shadow_v"] = float(np.clip(1 - 2 * (sy.max() - (cy - ry)) / (2 * ry), -0.9, 0.9))
        out["iris_bottom_rgb"] = [int(v) for v in np.median(bp[botm], 0) * 255] if botm.sum() > 5 else out["iris_rgb"]
        if pupil.sum() >= 8:
            py, pxs = np.nonzero(pupil)
            x5, x95 = np.percentile(pxs, [5, 95]); y5, y95 = np.percentile(py, [5, 95])
            out["pupil_rx"] = float(np.clip(0.5 * (x95 - x5 + 1) / rx, 0.12, 0.6))
            out["pupil_ry"] = float(np.clip(0.5 * (y95 - y5 + 1) / ry, 0.12, 0.6))
            out["pupil_dx"] = float(np.clip((0.5 * (x5 + x95) - cx) / rx, -0.3, 0.3))
            out["pupil_dy"] = float(np.clip(-(0.5 * (y5 + y95) - cy) / ry, -0.3, 0.3))
            out["pupil_rgb"] = [int(v) for v in np.median(rgbf[pupil], 0) * 255]
        else:
            out.update({"pupil_rx": 0.2, "pupil_ry": 0.3, "pupil_dx": 0.0, "pupil_dy": 0.0,
                        "pupil_rgb": [int(0.45 * v) for v in out["iris_top_rgb"]], "pupil_default": True})
        lab, n = ndimage.label(hl_mask)
        hls = []
        for k in range(1, n + 1):
            yy, xx = np.nonzero(lab == k)
            if len(xx) < 6:
                continue
            x5, x95 = np.percentile(xx, [5, 95]); y5, y95 = np.percentile(yy, [5, 95])
            hls.append({"dx": (0.5 * (x5 + x95) - cx) / rx, "dy": -(0.5 * (y5 + y95) - cy) / ry,
                        "rx": min(0.5, 0.5 * (x95 - x5 + 1) / rx), "ry": min(0.5, 0.5 * (y95 - y5 + 1) / rx), "n": int(len(xx))})
        out["highlights"] = sorted(hls, key=lambda h: -h["n"])[:3]
    else:
        out.update({"iris_rx": 0.55 * oa, "iris_ry": 0.7 * oa, "iris_dx": 0.0, "iris_dy": 0.0,
                    "iris_rgb": [80, 100, 160], "iris_top_rgb": [50, 60, 110], "iris_bottom_rgb": [110, 140, 200],
                    "pupil_rx": 0.3, "pupil_ry": 0.4, "pupil_dx": 0.0, "pupil_dy": 0.0, "pupil_rgb": [25, 20, 30], "highlights": []})
    out["sclera_rgb"] = [int(v) for v in _sclera_colour(rgb, e)]
    band = int(max(6, 0.6 * oe["b"]))
    a = line_alpha(rgb, skin_rgb, op, band)
    if p19 is not None:
        a[((p19 == 17) | (p19 == 2) | (p19 == 3)) & ~e["blob"]] = 0
        a[p19 == 6] = 0
    line = a > 0.5
    rows_all = np.arange(H)[:, None]
    upper = line & (rows_all < cyo)
    out["line_rgb"] = [int(v) for v in np.median(rgb[upper], 0)] if upper.sum() > 20 else [40, 30, 35]
    out["line_thickness"] = float(upper.sum() / max(1.0, 2 * oe["a"])) / unit_v
    lash = np.zeros(N_LASH, np.float32)
    for k, th in enumerate(LASH_THETAS):
        ex, ey = math.cos(th), -math.sin(th)
        reach, edge = 0.0, None
        for t in np.arange(2.0, 4.0 * oe["b"] + band, 1.0):
            xx, yy = int(round(cxo + ex * t)), int(round(cyo + ey * t))
            if not (0 <= xx < W and 0 <= yy < H):
                break
            if op[yy, xx]:
                edge = t
            elif line[yy, xx] and edge is not None:
                reach = t
        L = (reach - edge) * float(np.linalg.norm(Minv @ np.array([ex, ey]))) if (edge is not None and reach > 0) else 0.0
        lash[k] = max(0.0, min(L, 0.45 * ob))
    out["lashes"] = (lash[::-1] if mirrored else lash).tolist()
    out["brow"], out["brow_default"] = [], True
    if p19 is not None:
        x0b, y0b, x1b, y1b = [int(v) for v in e["box"]]
        cols = np.arange(W)[None, :]
        near = ((p19 == 2) | (p19 == 3)) & (np.abs(cols - 0.5 * (x0b + x1b)) < 1.3 * (x1b - x0b)) & (rows_all < y0b + 0.2 * (y1b - y0b))
        if near.sum() > 40:
            bx = np.nonzero(near.any(0))[0]
            xs_c, ys_c, hw_c = [], [], []
            for x in range(int(bx.min()), int(bx.max()) + 1):
                col = np.nonzero(near[:, x])[0]
                if len(col) >= 1:
                    xs_c.append(x); ys_c.append(col.mean()); hw_c.append(0.5 * (col.max() - col.min() + 1))
            span = bx.max() - bx.min()
            if len(xs_c) >= 8 and span >= 0.75 * 2 * oe["a"]:
                xs_c, ys_c, hw_c = np.array(xs_c), np.array(ys_c), np.array(hw_c)
                py = np.polyfit(xs_c, ys_c, 2)
                pw = np.polyfit(xs_c, hw_c, 2)
                pts = []
                for x in np.linspace(xs_c.min(), xs_c.max(), 14):
                    q = vec(x - cxo, float(np.polyval(py, x)) - cyo)
                    pts.append((sgn * float(q[0]), float(q[1]), max(1.0, float(np.polyval(pw, x))) / unit_v))
                out["brow"] = pts[::-1] if mirrored else pts
                out["brow_default"] = False
                out["brow_rgb"] = [int(v) for v in np.median(rgb[near], 0)]
    if p19 is not None and (p19 == 17).sum() > 200:
        out["hair_rgb"] = [int(v) for v in np.median(rgb[p19 == 17], 0)]
    out["_debug"] = dbg
    return out


def debug_analysis(e, spec, rgb, path, pad=1.3):
    """Save the eye crop with the outlines of the opening (green), the iris core (cyan), the pupil (magenta), the
    lid shadow (orange) and the highlights (white), and the fitted iris ellipse (yellow).
    """
    oe, dbg = e["ellipse"], spec.get("_debug", {})
    cx, cy = oe["c"]
    r = pad * max(oe["a"], oe["b"]) * 1.4
    box = (int(cx - r), int(cy - r), int(cx + r), int(cy + r))
    im = Image.fromarray(rgb).convert("RGB")
    ov = np.array(im).astype(np.float32)
    for mask, col in ((e["opening"], (0, 255, 0)), (dbg.get("core"), (0, 220, 255)), (dbg.get("pupil"), (255, 0, 255)),
                      (dbg.get("shadow"), (255, 140, 0)), (dbg.get("hl"), (255, 255, 255))):
        if mask is None:
            continue
        edge = mask & ~ndimage.binary_erosion(mask)
        ov[edge] = col
    im = Image.fromarray(ov.astype(np.uint8))
    d = ImageDraw.Draw(im)
    fe = dbg.get("fe")
    if fe:
        d.ellipse((fe["cx"] - fe["rx"], fe["cy"] - fe["ry"], fe["cx"] + fe["rx"], fe["cy"] + fe["ry"]), outline=(255, 220, 0), width=2)
    im.crop(box).resize((384, 384), Image.NEAREST).save(path)


def _mean_rgb(cols):
    return [int(round(float(np.mean([c[i] for c in cols])))) for i in range(3)]


def combine(specs):
    """Average the sizes and colours of the analyses of one side (own eye, other eye mirrored); gaze, highlights
    and the pupil offset from the first (largest) one; the brow from the first non-default one.
    """
    out = dict(specs[0])
    for k in ("opening_a", "opening_b", "opening_tilt", "iris_rx", "iris_ry", "pupil_rx", "pupil_ry", "line_thickness"):
        out[k] = float(np.mean([s[k] for s in specs]))
    sv = [s["shadow_v"] for s in specs if "shadow_v" in s]
    if sv:
        out["shadow_v"] = float(np.mean(sv))
    for k in ("iris_rgb", "iris_top_rgb", "iris_bottom_rgb", "pupil_rgb", "sclera_rgb", "line_rgb"):
        out[k] = _mean_rgb([s[k] for s in specs])
    out["lashes"] = np.mean([s["lashes"] for s in specs], 0).tolist()
    for s in specs:
        if not s["brow_default"]:
            out["brow"], out["brow_default"], out["brow_rgb"] = s["brow"], False, s["brow_rgb"]
            break
    out["n_sources"] = len(specs)
    return out


def _face_h(f):
    return max(1.0, f["chin"][1] - f["forehead"][1]) if f.get("chin") and f.get("forehead") else None


def load_source(src):
    rgba = Image.open(M0 / f"{src}.png").convert("RGBA")
    img = Image.new("RGB", rgba.size, (255, 255, 255))
    img.paste(rgba, (0, 0), rgba)
    rgb = np.asarray(img)
    labels = np.asarray(Image.open(M1 / f"{src}_parts.png"))
    p19p = M1 / f"{src}_parse19.png"
    p19 = np.asarray(Image.open(p19p)) if p19p.exists() else None
    f = json.loads((M1 / f"{src}.json").read_text())
    return rgb, labels, p19, f


def analyse(stem, m3_dir, tpl, src_stem=None, dbg_dir=None):
    """Analyse both eyes of <stem>: head, pose and scale from the fitted drawing, the eye pixels from <src_stem>
    (the drawing itself, or a clean frontal redraw whose scale is matched by the eye spacing, else the face
    height, and whose yaw is taken as zero). Returns the analysis dict, or None without a usable eye.
    """
    params = json.loads((m3_dir / stem / "params.json").read_text())
    V = head_vertices(m3_dir, stem)
    pose = pose_tensors(params)
    unit = float(params["scale_px_per_unit"])
    rgb, labels, p19, f = load_source(src_stem or stem)
    yaw = params["pose_deg"]["yaw"]
    if src_stem and src_stem != stem:
        cs = [socket_frame(V, rim_loop(s))["c"] for s in ("xneg", "xpos")]
        iod_c = float(np.linalg.norm(cs[1] - cs[0]))
        ec = [np.array(e["center"], np.float64) for e in f.get("eyes", [])]
        if len(ec) >= 2 and iod_c > 1e-6:
            unit = float(np.linalg.norm(ec[1] - ec[0])) / iod_c
        else:
            f0 = json.loads((M1 / f"{stem}.json").read_text())
            h0, h1 = _face_h(f0), _face_h(f)
            if h0 and h1:
                unit = unit * h1 / h0
        yaw = 0.0
    skin_rgb = np.median(rgb[p19 == 1], 0) if p19 is not None and (p19 == 1).sum() > 100 else np.array(m3_eyes.SKIN_RGB)
    eyes = [e for e in drawn_eyes(src_stem or stem, rgb, labels, p19, f) if e is not None and e["ellipse"] is not None]
    use = {"xneg": eyes[0] if len(eyes) > 0 else None, "xpos": eyes[1] if len(eyes) > 1 else None}
    good = {s: bool(e is not None and e["ok"] and e["hair_frac"] < 0.35) for s, e in use.items()}
    if good["xneg"] and good["xpos"] and abs(yaw) > 12:
        good["xpos" if yaw > 0 else "xneg"] = False
    if not any(good.values()):
        return None
    from m3_fit_face import rotation
    if src_stem and src_stem != stem:
        R = np.eye(3)
    else:
        R = rotation(pose["roll"], pose["yaw"], pose["pitch"]).numpy()
    Ms = {}
    for s in ("xneg", "xpos"):
        fr = socket_frame(V, rim_loop(s))
        ru, rv = R @ fr["u"], R @ fr["v"]
        Ms[s] = unit * np.array([[ru[0], rv[0]], [-ru[1], -rv[1]]], np.float64)
    own = {s: analyse_eye(use[s], rgb, p19, skin_rgb, Ms[s], mirrored=False) for s in good if good[s]}
    dbg_dir = Path(dbg_dir) if dbg_dir else OUT / stem
    dbg_dir.mkdir(parents=True, exist_ok=True)
    for s in own:
        debug_analysis(use[s], own[s], rgb, dbg_dir / f"analysis_{s}.png")
    per, source = {}, {}
    for s in ("xneg", "xpos"):
        o = "xpos" if s == "xneg" else "xneg"
        specs = []
        if good[s]:
            specs.append(own[s])
        if good[o]:
            specs.append(analyse_eye(use[o], rgb, p19, skin_rgb, Ms[o], mirrored=True))
        specs.sort(key=lambda d: -d["opening_area_px"])
        per[s] = combine(specs)
        source[s] = "+".join(("own" if not d["mirrored"] else "mirror") for d in specs)
    return {"stem": stem, "src": src_stem or stem, "params": params, "V": V, "pose": pose, "unit": unit,
            "skin_rgb": [int(v) for v in skin_rgb], "source": source, "good": good, "eyes": per, "rgb": rgb, "f": f}


def uv_sphere(n_u=36, n_v=18):
    vs, fs = [], []
    for i in range(n_v + 1):
        phi = math.pi * i / n_v
        for j in range(n_u):
            th = 2 * math.pi * j / n_u
            vs.append([math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi)])
    for i in range(n_v):
        for j in range(n_u):
            a = i * n_u + j; b = i * n_u + (j + 1) % n_u; c = (i + 1) * n_u + j; d = (i + 1) * n_u + (j + 1) % n_u
            if i > 0:
                fs.append([a, c, b])
            if i < n_v - 1:
                fs.append([b, c, d])
    return np.array(vs, np.float32), np.array(fs, np.int64)


def disc(n_r=8, n_t=48):
    """Unit disc: a (r, theta) grid with the centre; planar UVs in [0, 1] (image rows down).
    Returns (vertices, faces, uv).
    """
    vs = [[0.0, 0.0]]
    for i in range(1, n_r + 1):
        r = i / n_r
        for j in range(n_t):
            th = 2 * math.pi * j / n_t
            vs.append([r * math.cos(th), r * math.sin(th)])
    fs = []
    for j in range(n_t):
        fs.append([0, 1 + j, 1 + (j + 1) % n_t])
    for i in range(1, n_r):
        for j in range(n_t):
            a = 1 + (i - 1) * n_t + j; b = 1 + (i - 1) * n_t + (j + 1) % n_t; c = 1 + i * n_t + j; d = 1 + i * n_t + (j + 1) % n_t
            fs += [[a, c, b], [b, c, d]]
    vs = np.array(vs, np.float32)
    uv = np.stack([(vs[:, 0] + 1) * 0.5, 1 - (vs[:, 1] + 1) * 0.5], 1)
    return vs, np.array(fs, np.int64), uv.astype(np.float32)


def iris_texture(spec, size=256):
    """Generated iris: the measured colours as a top-to-bottom gradient, a darker limbal ring, the pupil as the
    measured dark ellipse. RGBA; the unit circle is the iris ellipse.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    u, v = (xx + 0.5) / size * 2 - 1, 1 - (yy + 0.5) / size * 2
    r = np.sqrt(u ** 2 + v ** 2)
    top, bot = np.array(spec["iris_top_rgb"], np.float32), np.array(spec["iris_bottom_rgb"], np.float32)
    mid = np.array(spec["iris_rgb"], np.float32)
    t = np.clip((v + 1) / 2, 0, 1)[..., None]
    col = np.where(t > 0.5, mid + (top - mid) * (t - 0.5) * 2, bot + (mid - bot) * t * 2)
    if "shadow_v" in spec:
        sm = np.clip((v - spec["shadow_v"]) / 0.15 + 0.5, 0, 1)[..., None]
        col = col * (1 - sm) + top * sm
    ring = np.clip((r - 0.80) / 0.20, 0, 1)[..., None]
    col = col * (1 - 0.5 * ring)
    pup = np.array(spec["pupil_rgb"], np.float32)
    pr = np.sqrt(((u - spec["pupil_dx"]) / spec["pupil_rx"]) ** 2 + ((v - spec["pupil_dy"]) / spec["pupil_ry"]) ** 2)
    soft = 0.06 if max(spec["pupil_rx"], spec["pupil_ry"]) < 0.45 else 0.25
    pm = np.clip((1 - pr) / soft + 0.5, 0, 1)[..., None]
    col = col * (1 - pm) + pup * pm
    a = np.clip((1.0 - r) / 0.03 + 0.5, 0, 1)
    tex = np.concatenate([np.clip(col, 0, 255), a[..., None] * 255], -1).astype(np.uint8)
    return Image.fromarray(tex, "RGBA")


def iris_texture_from_image(path, size=256):
    """Iris texture from a supplied iris disc image (white or transparent background): its non-background
    pixels make the disc; the disc's bounding box is mapped onto the unit circle. Returns an RGBA image,
    or None when no disc is found.
    """
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im).astype(np.float32)
    m = (arr[..., 3] > 128) if (arr[..., 3] < 250).any() else ((255 - arr[..., :3].min(-1)) > 28)
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=2))
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy, rr = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * max(x1 - x0, y1 - y0)
    box = (int(round(cx - rr)), int(round(cy - rr)), int(round(cx + rr)), int(round(cy + rr)))
    rgba = np.concatenate([arr[..., :3], m[..., None] * 255.0], -1).astype(np.uint8)
    crop = Image.fromarray(rgba, "RGBA").crop(box).resize((size, size), Image.LANCZOS)
    out = np.asarray(crop).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.sqrt(((xx + 0.5) / size * 2 - 1) ** 2 + ((yy + 0.5) / size * 2 - 1) ** 2)
    out[..., 3] = np.minimum(out[..., 3], np.clip((1.0 - r) / 0.03 + 0.5, 0, 1) * 255)
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def prim(pos, idx, colour=None, tex=None, uv=None, double=False, queue=2000, blend=0, name="", side=""):
    import render_vroid_portrait as R
    if tex is None:
        tex = Image.new("RGBA", (2, 2), tuple(int(v) for v in colour) + (255,))
        uv = np.zeros((len(pos), 2), np.float32)
    return {"pos": np.asarray(pos, np.float32), "uv": np.asarray(uv, np.float32), "idx": np.asarray(idx, np.int64),
            "tex": torch.tensor(np.asarray(tex.convert("RGBA"), np.float32) / 255.0, device=R.dev), "factor": np.ones(4, np.float32),
            "blend": blend, "cutoff": 0.5, "shade": np.ones(3, np.float32), "shade_shift": 0.0, "shade_toony": 0.9,
            "double": double, "queue": queue, "name": name, "mesh": "Eye", "side": side}


def socket_frame(V, loop):
    """The socket's own frame: centre, in-plane axes u (toward +x), v (toward +y) and the outward normal n, from
    the rim loop; the rim in local coordinates, its half extents and its major-axis tilt.
    """
    R = V[loop]
    c = R.mean(0)
    X = R - c
    _, vec = np.linalg.eigh(X.T @ X)
    n = vec[:, 0]
    if n[2] < 0:
        n = -n
    u = np.array([1.0, 0, 0]) - n[0] * n
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    loc = np.stack([X @ u, X @ v, X @ n], 1)
    cov = loc[:, :2].T @ loc[:, :2]
    _, ev = np.linalg.eigh(cov)
    tilt = math.atan2(ev[1, 1], ev[0, 1])
    tilt = ((tilt + math.pi / 2) % math.pi) - math.pi / 2
    hw = 0.5 * (loc[:, 0].max() - loc[:, 0].min())
    hh = 0.5 * (loc[:, 1].max() - loc[:, 1].min())
    return {"c": c, "u": u, "v": v, "n": n, "loc": loc, "hw": float(hw), "hh": float(hh), "tilt": float(tilt)}


def to_world(fr, a, b, h):
    return fr["c"] + np.outer(a, fr["u"]) + np.outer(b, fr["v"]) + np.outer(h, fr["n"])


def regularise_sockets(V, tpl, specs):
    """Give both socket rims the template rim's clean shape, scaled (in its principal frame) to the drawn
    opening's half-axes averaged over the two sides, rotated to the drawn tilt and placed in a frame symmetric
    across the midline; the skin around each rim follows with a smooth falloff. Returns (V', record).
    """
    V = V.copy()
    Vt = tpl["V"].numpy()
    skin = tpl["skin_v"].numpy()
    loops = {s: rim_loop(s) for s in ("xneg", "xpos")}
    fr_t = {s: socket_frame(Vt, loops[s]) for s in loops}
    fr_f = {s: socket_frame(V, loops[s]) for s in loops}
    cx = 0.5 * (abs(fr_f["xneg"]["c"][0]) + abs(fr_f["xpos"]["c"][0]))
    cy = 0.5 * (fr_f["xneg"]["c"][1] + fr_f["xpos"]["c"][1])
    cz = 0.5 * (fr_f["xneg"]["c"][2] + fr_f["xpos"]["c"][2])
    n_pos = 0.5 * (fr_f["xneg"]["n"] * np.array([-1.0, 1, 1]) + fr_f["xpos"]["n"])
    n_pos /= np.linalg.norm(n_pos)
    a = 0.5 * (specs["xneg"]["opening_a"] + specs["xpos"]["opening_a"])
    b = 0.5 * (specs["xneg"]["opening_b"] + specs["xpos"]["opening_b"])
    disp = np.zeros_like(V)
    rec = {"a": float(a), "b": float(b)}
    for s in loops:
        sgn = -1.0 if s == "xneg" else 1.0
        c = np.array([sgn * cx, cy, cz])
        n = n_pos * np.array([sgn, 1.0, 1.0])
        u = np.array([1.0, 0, 0]) - n[0] * n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        lt = fr_t[s]["loc"]
        ct, st = math.cos(-fr_t[s]["tilt"]), math.sin(-fr_t[s]["tilt"])
        p, q = lt[:, 0] * ct - lt[:, 1] * st, lt[:, 0] * st + lt[:, 1] * ct
        hp, hq = 0.5 * (p.max() - p.min()), 0.5 * (q.max() - q.min())
        p, q = (p - 0.5 * (p.max() + p.min())) * a / hp, (q - 0.5 * (q.max() + q.min())) * b / hq
        tilt = specs[s]["opening_tilt"]
        ct, st = math.cos(tilt), math.sin(tilt)
        qa, qb = p * ct - q * st, p * st + q * ct
        qh = lt[:, 2] * 0.5 * (a / hp + b / hq)
        target = c + np.outer(qa, u) + np.outer(qb, v) + np.outer(qh, n)
        d = target - V[loops[s]]
        disp[loops[s]] = d
        near = np.nonzero(skin)[0]
        near = near[~np.isin(near, loops[s])]
        dist = np.linalg.norm(V[near][:, None, :] - V[loops[s]][None, :, :], axis=2)
        dmin = dist.min(1)
        sel = dmin < 1.6 * a
        w = np.exp(-(dist[sel] / (0.5 * a)) ** 2)
        d_near = (w @ d) / np.maximum(1e-9, w.sum(1))[:, None]
        fall = np.exp(-(dmin[sel] / (0.7 * a)) ** 2)
        disp[near[sel]] += d_near * fall[:, None]
        rec[s] = {"rim_move_mean": float(np.linalg.norm(d, axis=1).mean()), "rim_move_max": float(np.linalg.norm(d, axis=1).max()),
                  "tilt_deg": float(math.degrees(tilt)), "was": [fr_f[s]["hw"], fr_f[s]["hh"]]}
    return V + disp, rec


def skin_height(V, tpl):
    """Return a function giving z of the skin surface at points (x, y): the front-most skin triangle over the
    point, interpolated; the nearest vertex outside the mesh.
    """
    F = tpl["F"][tpl["part"] == 0]
    P = V[F].astype(np.float64)
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    ok = np.abs(det) > 1e-12
    det_s = np.where(ok, det, 1.0)
    sv = V[tpl["skin_v"].numpy()]
    near = NearestNDInterpolator(sv[:, :2], sv[:, 2])

    def f(xy):
        xy = np.asarray(xy, np.float64)
        out = np.full(len(xy), np.nan)
        for i, (x, y) in enumerate(xy):
            l1 = ((b[:, 0] - x) * (c[:, 1] - y) - (c[:, 0] - x) * (b[:, 1] - y)) / det_s
            l2 = ((c[:, 0] - x) * (a[:, 1] - y) - (a[:, 0] - x) * (c[:, 1] - y)) / det_s
            l3 = 1 - l1 - l2
            inside = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if inside.any():
                out[i] = (l1[inside] * a[inside, 2] + l2[inside] * b[inside, 2] + l3[inside] * c[inside, 2]).max()
        bad = np.isnan(out)
        if bad.any():
            out[bad] = near(xy[bad])
        return out
    return f


def build_side(side, A, V, tpl, skin_z, iris_image=None):
    """Geometry of one eye in the canonical frame: eyeball, iris, highlights, lid band, lashes,
    brow. Returns (prims, record).
    """
    spec = A["eyes"][side]
    loop = rim_loop(side)
    fr = socket_frame(V, loop)
    rim_w = V[loop]
    loc, hw, hh = fr["loc"], fr["hw"], fr["hh"]
    n = len(loop)
    irx, iry = spec["iris_rx"], spec["iris_ry"]
    idx, idy = spec["iris_dx"], spec["iris_dy"]
    prims = []
    ax = max(1.25 * hw, 1.2 * (irx + abs(idx)))
    ay = max(1.25 * hh, 1.2 * (iry + abs(idy)))
    az = 0.45 * hw
    margin = 0.0025
    cap = az * np.sqrt(np.clip(1 - (loc[:, 0] / ax) ** 2 - (loc[:, 1] / ay) ** 2, 0, None))
    h0 = float(np.min(loc[:, 2] - margin + az - cap))
    cz = h0 - az

    def z_ball(a, b):
        return cz + az * np.sqrt(np.clip(1 - (a / ax) ** 2 - (b / ay) ** 2, 0, None))

    depth = 0.18 * irx

    def dent(a, b):
        return depth * np.clip(1 - ((a - idx) / (1.05 * irx)) ** 2 - ((b - idy) / (1.05 * iry)) ** 2, 0, 1)

    sv, sf = uv_sphere()
    ba, bb, bh = sv[:, 0] * ax, sv[:, 1] * ay, cz + sv[:, 2] * az
    bh = bh - dent(ba, bb) * (sv[:, 2] > 0)
    prims.append(prim(to_world(fr, ba, bb, bh), sf, colour=spec["sclera_rgb"], name="eyeball", side=side))
    dv, df, duv = disc()
    ia, ib = idx + dv[:, 0] * irx, idy + dv[:, 1] * iry
    ih = z_ball(ia, ib) - dent(ia, ib) + 0.0012
    tex = iris_texture_from_image(iris_image) if iris_image else None
    tex = tex or iris_texture(spec)
    prims.append(prim(to_world(fr, ia, ib, ih), df, tex=tex, uv=duv, blend=1, queue=2450, name="iris", side=side))
    hv, hf, _ = disc(1, 24)
    for h in (spec.get("highlights", []) if tex is not None and not iris_image else []):
        ha, hb = idx + h["dx"] * irx + hv[:, 0] * h["rx"] * irx, idy + h["dy"] * iry + hv[:, 1] * h["ry"] * irx
        hh_ = z_ball(ha, hb) - dent(ha, hb) + 0.003
        prims.append(prim(to_world(fr, ha, hb, hh_), hf, colour=[250, 250, 252], queue=3000, name="highlight", side=side))
    w_up = float(np.clip(spec["line_thickness"], 0.12 * hh, 0.4 * hh))
    w_lo = float(np.clip(0.3 * w_up, 0.06 * hh, 0.15 * hh))
    upper = loc[:, 1] > 0
    d_in = -loc[:, :2] / np.maximum(1e-6, np.linalg.norm(loc[:, :2], axis=1))[:, None]
    inner = np.zeros((n, 3))
    for i in range(n):
        w = w_up if upper[i] else w_lo
        inner[i, :2] = loc[i, :2] + d_in[i] * w
        inner[i, 2] = z_ball(inner[i, 0], inner[i, 1]) + 0.0008
    inner_w = to_world(fr, inner[:, 0], inner[:, 1], inner[:, 2])
    skin_mix = [int(0.5 * a + 0.5 * b) for a, b in zip(spec["line_rgb"], A["skin_rgb"])]
    for which, sel, col in (("upper", lambda i, j: upper[i] or upper[j], spec["line_rgb"]),
                            ("lower", lambda i, j: not (upper[i] or upper[j]), skin_mix)):
        pos, idx_ = [], []
        for i in range(n):
            j = (i + 1) % n
            if not sel(i, j):
                continue
            k = len(pos)
            pos += [rim_w[i], rim_w[j], inner_w[i], inner_w[j]]
            idx_ += [[k, k + 2, k + 1], [k + 1, k + 2, k + 3]]
        if pos:
            prims.append(prim(np.array(pos), np.array(idx_), colour=col, double=True, queue=3000, name=f"lid_{which}", side=side))
    lash = np.asarray(spec.get("lashes", []), np.float32)
    pos, idx_ = [], []
    if len(lash) == N_LASH:
        for i in range(n):
            j = (i + 1) % n
            if not (upper[i] and upper[j]):
                continue
            mid = 0.5 * (loc[i, :2] + loc[j, :2])
            phi = math.atan2(mid[1], mid[0]) % math.pi
            L = float(np.interp(phi, LASH_THETAS, lash))
            if L < 0.004:
                continue
            o = mid / max(1e-6, np.linalg.norm(mid))
            tip_xy = (fr["c"] + (mid[0] + o[0] * L) * fr["u"] + (mid[1] + o[1] * L) * fr["v"])[:2]
            tip = np.array([tip_xy[0], tip_xy[1], float(skin_z(tip_xy[None])[0]) + 0.006])
            k = len(pos)
            pos += [rim_w[i] + 0.002 * fr["n"], rim_w[j] + 0.002 * fr["n"], tip]
            idx_ += [[k, k + 1, k + 2]]
    if pos:
        prims.append(prim(np.array(pos), np.array(idx_), colour=spec["line_rgb"], double=True, queue=4500, name="lashes", side=side))
    brow = spec.get("brow", [])
    if spec.get("brow_default", True) or len(brow) < 3:
        a_, b_ = spec["opening_a"], spec["opening_b"]
        sgn = -1.0 if side == "xneg" else 1.0
        brow = []
        for t in np.linspace(-1.0, 1.0, 14):
            dx = sgn * t * 1.35 * a_
            dy = 1.55 * b_ + 0.45 * b_ * (1 - t * t) - 0.25 * b_ * max(0.0, t)
            brow.append((dx, dy, (0.13 - 0.05 * (t + 1) / 2) * b_))
        colour = spec.get("hair_rgb", spec["line_rgb"])
    else:
        colour = spec.get("brow_rgb", spec["line_rgb"])
    pts = np.array(brow, np.float64)
    xy = fr["c"][:2][None, :] + pts[:, :2]
    z = skin_z(xy) + 0.010
    pos = []
    for k_ in range(len(pts)):
        p0 = pts[max(0, k_ - 1)]; p1 = pts[min(len(pts) - 1, k_ + 1)]
        t = np.array([p1[0] - p0[0], p1[1] - p0[1]]); t = t / max(1e-6, np.linalg.norm(t))
        nrm = np.array([-t[1], t[0]])
        w = float(np.clip(pts[k_, 2], 0.004, 0.03))
        pos += [[xy[k_, 0] + nrm[0] * w, xy[k_, 1] + nrm[1] * w, z[k_]], [xy[k_, 0] - nrm[0] * w, xy[k_, 1] - nrm[1] * w, z[k_]]]
    idx_ = []
    for k_ in range(len(pts) - 1):
        a0 = 2 * k_
        idx_ += [[a0, a0 + 2, a0 + 1], [a0 + 1, a0 + 2, a0 + 3]]
    prims.append(prim(np.array(pos), np.array(idx_), colour=colour, double=True, queue=3000, name="brow", side=side))
    record = {"ball": [float(ax), float(ay), float(az)], "ball_pole_h": float(h0), "rim_h_range": [float(loc[:, 2].min()), float(loc[:, 2].max())],
              "socket": [float(hw), float(hh)], "iris": [float(irx), float(iry), float(idx), float(idy)],
              "n_highlights": len(spec.get("highlights", [])), "lid_w": [w_up, w_lo],
              "lashes_max": float(lash.max()) if len(lash) else 0.0, "brow_default": bool(spec.get("brow_default", True)),
              "iris_image": bool(iris_image)}
    return prims, record


def head_prims(V, tpl, skin_rgb):
    F, part = tpl["F"], tpl["part"]
    return [prim(V, F[part == 0], colour=skin_rgb, name="skin"), prim(V, F[part == 3], colour=[196, 92, 96], name="mouth")]


def posed(prims, pose):
    out = []
    for p in prims:
        _, Vc = project_np(p["pos"], pose)
        q = dict(p); q["pos"] = Vc.astype(np.float32)
        out.append(q)
    return out


def render_sheet(stem, A, prims, out_path, size=448):
    import nvdiffrast.torch as dr
    import render_vroid_portrait as R
    ctx = dr.RasterizeCudaContext()
    tpl = load_template()
    head = head_prims(A["V"], tpl, A["skin_rgb"])
    V, pose = A["V"], A["pose"]
    rims = np.concatenate([V[rim_loop(s)] for s in ("xneg", "xpos")])
    xy, _ = project_np(rims, pose)
    cx, cy = 0.5 * (xy[:, 0].min() + xy[:, 0].max()), 0.5 * (xy[:, 1].min() + xy[:, 1].max())
    S = max(64.0, 2.0 * (xy[:, 0].max() - xy[:, 0].min()), 3.2 * (xy[:, 1].max() - xy[:, 1].min()))
    src_img = Image.open(M0 / f"{stem}.png").convert("RGBA")
    base = Image.new("RGB", src_img.size, (255, 255, 255)); base.paste(src_img, (0, 0), src_img)
    pad = int(S)
    canvas = Image.new("RGB", (base.width + 2 * pad, base.height + 2 * pad), (255, 255, 255)); canvas.paste(base, (pad, pad))
    box = (int(cx - S / 2) + pad, int(cy - S / 2) + pad, int(cx + S / 2) + pad, int(cy + S / 2) + pad)
    draw_tile = canvas.crop(box).resize((size, size), Image.LANCZOS)
    s = float(pose["scale"]); tx, ty = float(pose["tx"]), float(pose["ty"])
    centre = np.array([(cx - tx) / s, -(cy - ty) / s, 0.0], np.float32)
    posed_tile = Image.fromarray(R.render(posed(head + prims, pose), centre, S / (2 * s), 0.0, 0.0, size=size, style="flat", ctx=ctx))
    blend = Image.blend(draw_tile, posed_tile, 0.5)
    eye_c = np.array([0.0, float(tpl["eye_y"]), 0.3])
    tiles2 = []
    for yaw in (0.0, 30.0, 60.0, 90.0):
        use = prims
        if yaw >= 75:
            Rm = R.view_rotation(yaw, 0.0).cpu().numpy()
            depth = {sd: float((Rm @ (V[rim_loop(sd)].mean(0) - eye_c))[2]) for sd in ("xneg", "xpos")}
            far = min(depth, key=depth.get)
            use = [p for p in prims if p.get("side") != far]
        tiles2.append(Image.fromarray(R.render(head + use, eye_c, 0.32, yaw, size=size, style="flat", ctx=ctx)))
    gap = 8
    sheet = Image.new("RGB", (4 * size + 3 * gap, 2 * size + 3 * gap + 40), "white")
    d = ImageDraw.Draw(sheet)
    for i, t in enumerate((draw_tile, posed_tile, blend)):
        sheet.paste(t, (i * (size + gap), 28))
    for i, t in enumerate(tiles2):
        sheet.paste(t, (i * (size + gap), size + 2 * gap + 40))
    src = A["src"] if A["src"] != stem else "drawing"
    d.text((4, 6), f"{stem}  eye as a model · row 1: {src} | model in the fitted pose | blend   · row 2: yaw 0 / 30 / 60 / 90   "
                   f"(sources {A['source']}, iris {'image' if A.get('iris_image') else 'generated'})", fill=(30, 30, 30))
    sheet.save(out_path, quality=92)


def run(stem, m3_dir, out_dir, tpl, src_stem=None, iris_image=None, regularise=True, verbose=True):
    d = out_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    A = analyse(stem, m3_dir, tpl, src_stem, d)
    if A is None:
        (d / "eye.json").write_text(json.dumps({"stem": stem, "ok": False}, indent=1))
        if verbose:
            print(f"{stem}: no usable eye", flush=True)
        return None
    A["iris_image"] = iris_image
    reg = None
    if regularise:
        A["V"], reg = regularise_sockets(A["V"], tpl, A["eyes"])
    V = A["V"]
    np.savez(d / "eye_head.npz", vertices=V.astype(np.float32))
    skin_z = skin_height(V, tpl)
    prims, recs = [], {}
    for side in ("xneg", "xpos"):
        p, r = build_side(side, A, V, tpl, skin_z, iris_image)
        prims += p
        recs[side] = r
    np.savez(d / "eye_prims.npz", **{f"{i}_{p['name']}_pos": p["pos"] for i, p in enumerate(prims)},
             **{f"{i}_{p['name']}_idx": p["idx"] for i, p in enumerate(prims)})
    spec = {s: {k: v for k, v in A["eyes"][s].items() if k not in ("lashes", "_debug")} for s in ("xneg", "xpos")}
    (d / "eye.json").write_text(json.dumps({"stem": stem, "ok": True, "src": A["src"], "source": A["source"], "good": A["good"],
                                            "skin_rgb": A["skin_rgb"], "unit_px": A["unit"], "iris_image": str(iris_image) if iris_image else None,
                                            "sockets": reg, "spec": spec, "geometry": recs}, indent=1))
    for s in ("xneg", "xpos"):
        iris_texture(A["eyes"][s]).save(d / f"iris_{s}.png")
    render_sheet(stem, A, prims, d / "eye_sheet.jpg")
    if verbose:
        e = A["eyes"]["xneg"]; g = recs["xneg"]
        rs = f" sockets a {reg['a']:.3f} b {reg['b']:.3f} moved {reg['xneg']['rim_move_mean']:.4f}/{reg['xpos']['rim_move_mean']:.4f}" if reg else ""
        print(f"{stem}: src {A['src']} sources {A['source']} iris r {e['iris_rx']:.3f}x{e['iris_ry']:.3f} off ({e['iris_dx']:+.3f},{e['iris_dy']:+.3f}) "
              f"pupil {e['pupil_rx']:.2f}x{e['pupil_ry']:.2f} hl {len(e.get('highlights', []))} lid_w {g['lid_w'][0]:.3f} "
              f"lash max {g['lashes_max']:.3f} brow {'default' if g['brow_default'] else 'drawn'} ball pole {g['ball_pole_h']:+.4f} "
              f"rim h {g['rim_h_range'][0]:+.3f}..{g['rim_h_range'][1]:+.3f}{rs}", flush=True)
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--m3-dir", default=str(ROOT / "outputs" / "m3"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--src-stem", default=None, help="stem whose M0 / M1 outputs supply the eye pixels (a clean frontal redraw; default: the "
                                                     "drawing itself)")
    ap.add_argument("--iris-image", default=None, help="iris disc image used as the iris texture (default: a generated texture)")
    ap.add_argument("--no-regularise", action="store_true", help="keep the fitted sockets as they are (no regularisation of the socket rims)")
    args = ap.parse_args()
    tpl = load_template()
    m3_dir, out_dir = Path(args.m3_dir), Path(args.out)
    stems = args.stems or sorted(p.name for p in m3_dir.iterdir() if (p / "canonical.npz").exists())
    for s in stems:
        run(s, m3_dir, out_dir, tpl, src_stem=args.src_stem, iris_image=args.iris_image, regularise=not args.no_regularise)


if __name__ == "__main__":
    main()
