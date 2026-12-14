"""The common metrics of a fitted head against the hand-annotated marks, in the 590-px picture.

The head under its fitted pose is projected into the M0 crop and mapped back to the picture. Fields
written: eye_corner_px (corner vertices to the marked corners), eye_width_px, lid_line_px (upper / lower
rim polyline to the marked lid line), eye_open_iou (filled rim against the marked opening),
face_outline_px (marked outline points to the boundary of the front-facing skin), nose_mouth_px (nose tip
and base, mouth corners, slit centre).
Usage: python module3_vroid_rig/vroidfit_metrics.py --version <name>=<m3_dir> [--mesh refined.npz]
Writes: outputs/vroidfit/common_metrics_vroid.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
import vroidfit_common as vc  # noqa: E402
from m4_eyes import pose_tensors, project_np  # noqa: E402

FIELDS = ["eye_corner_px", "eye_width_px", "lid_line_px", "eye_open_iou", "face_outline_px", "nose_mouth_px"]


def load_tpl():
    t = np.load(vc.TPL, allow_pickle=True)
    names = [str(n) for n in t["landmark_names"]]
    seam = vc.mouth_seam(t["vertices"], t["faces"], t["face_part"], t["landmark_xyz"][names.index("mouth")])
    rims = {-1: np.asarray(t["eye_rim_xneg"]), 1: np.asarray(t["eye_rim_xpos"])}
    rim_edges = {-1: np.asarray(t["eye_rim_edges_xneg"]), 1: np.asarray(t["eye_rim_edges_xpos"])}
    feats = vc.template_features(t["vertices"], rims, seam)
    return {"V": t["vertices"], "F": t["faces"], "part": t["face_part"], "rims": rims, "rim_edges": rim_edges,
            "seam": seam, "feats": feats}


def outline_mask(Vs, F, part, pose, size):
    """Union of the front-facing skin triangles (part 0) projected into the crop frame."""
    xy, Vc = project_np(Vs, pose)
    Fs = F[part == 0]
    a, b, c = Vc[Fs[:, 0]], Vc[Fs[:, 1]], Vc[Fs[:, 2]]
    nz = np.cross(b - a, c - a)[:, 2]
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for f in Fs[nz > 0]:
        d.polygon([tuple(xy[i]) for i in f], fill=255)
    return np.asarray(im) > 0


def measure(stem, mesh_path, params_path, tpl, nc=False):
    params = json.loads(Path(params_path).read_text())
    pose = pose_tensors(params)
    z = np.load(mesh_path, allow_pickle=True)
    V = (z["vertices"] if "vertices" in z.files else z["V"]).astype(np.float32)
    F = z["faces"] if "faces" in z.files else (z["F"] if "F" in z.files else tpl["F"])
    part = z["part"] if "part" in z.files else tpl["part"]
    o, s = vc.m0_map(stem)
    mk = vc.load_marks(stem, nc=nc, frame="src")
    P = mk["points"]
    xy_c, _ = project_np(V, pose)
    xy = xy_c / s + o
    res = {"per_point": {}}
    corner_d, widths, lids, ious = [], {}, [], {}
    for side in (-1, 1):
        k = "L" if side == -1 else "R"
        outer_t, inner_t = P[f"eye_outer_{k}"], P[f"eye_inner_{k}"]
        loop = vc.ordered_loop(None, tpl["rim_edges"][side])
        poly = vc.densify(xy[loop], step=0.25, closed=True)
        m_outer, m_inner = xy[tpl["feats"][f"eye_outer_{k}"]], xy[tpl["feats"][f"eye_inner_{k}"]]
        d_o, d_i = float(np.linalg.norm(m_outer - outer_t)), float(np.linalg.norm(m_inner - inner_t))
        corner_d += [d_o, d_i]
        res["per_point"][f"eye_outer_{k}"], res["per_point"][f"eye_inner_{k}"] = round(d_o, 2), round(d_i, 2)
        widths[k] = {"model": round(float(np.linalg.norm(m_inner - m_outer)), 2), "marked": round(float(np.linalg.norm(inner_t - outer_t)), 2)}
        widths[k]["ratio"] = round(widths[k]["model"] / widths[k]["marked"], 3)
        up_m, lo_m = vc.split_lids(poly, m_outer, m_inner)
        d_up = vc.two_way_mean(vc.densify(up_m, 0.25), vc.densify(mk["upper"][side], 0.25))
        d_lo = vc.two_way_mean(vc.densify(lo_m, 0.25), vc.densify(mk["lower"][side], 0.25))
        lids += [d_up, d_lo]
        res["per_point"][f"lid_upper_{k}"], res["per_point"][f"lid_lower_{k}"] = round(d_up, 2), round(d_lo, 2)
        S = 4
        box = np.concatenate([poly, mk["opening"][side]])
        x0, y0 = np.floor(box.min(0)) - 2
        x1, y1 = np.ceil(box.max(0)) + 2
        shape = (int((y1 - y0) * S), int((x1 - x0) * S))
        a = vc.poly_mask((poly - [x0, y0]) * S, shape)
        b = vc.poly_mask((mk["opening"][side] - [x0, y0]) * S, shape)
        ious[k] = round(float((a & b).sum() / max(1, (a | b).sum())), 4)
    res["eye_corner_px"] = round(float(np.mean(corner_d)), 2)
    res["eye_width_px"] = widths
    res["lid_line_px"] = round(float(np.mean(lids)), 2)
    res["eye_open_iou"] = round(float(np.mean(list(ious.values()))), 4)
    res["eye_open_iou_per_eye"] = ious
    H = W = 1024
    skin_mask = outline_mask(V, F, part, pose, (W, H))
    edge = skin_mask & ~ndimage.binary_erosion(skin_mask)
    dt = ndimage.distance_transform_edt(~edge)
    od = []
    for n in vc.OUTLINE:
        pc = vc.to_crop(stem, P[n])
        x, y = int(round(pc[0])), int(round(pc[1]))
        d = float(dt[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)]) / s
        od.append(d)
        res["per_point"][n] = round(d, 2)
    res["face_outline_px"] = round(float(np.mean(od)), 2)
    hm = np.asarray(Image.open(vc.M1 / f"{stem}_head_mask.png").convert("L")) > 127
    hb = hm & ~ndimage.binary_erosion(hm)
    y_cut = min(vc.to_crop(stem, P["face_temple_L"])[1], vc.to_crop(stem, P["face_temple_R"])[1])
    yy, xx = np.nonzero(hb)
    sel = yy < y_cut
    res["cranium_px"] = round(float(dt[yy[sel], xx[sel]].mean()) / s, 2) if sel.any() else None
    d_raw = json.loads((vc.CF / ("marks_anime_nc" if nc else "marks_anime") / f"{vc.aid(stem)}_marks.json").read_text())
    top_row = np.nonzero(skin_mask.any(1))[0].min()
    res["crown_px"] = round(float(top_row / s + o[1] - d_raw["scalp_top_y"]), 2)
    f = tpl["feats"]
    model = {"nose_tip_center": xy[f["nose_tip_center"]], "nose_base_center": xy[f["nose_base_center"]],
             "mouth_corner_L": xy[f["mouth_corner_L"]], "mouth_corner_R": xy[f["mouth_corner_R"]],
             "lower_lip_center": xy[list(vc.TPL_MOUTH_MID)].mean(0)}
    nm = []
    for n in vc.NOSE_MOUTH:
        d = float(np.linalg.norm(model[n] - P[n]))
        nm.append(d)
        res["per_point"][n] = round(d, 2)
    res["nose_mouth_px"] = round(float(np.mean(nm)), 2)
    res["model_points_src"] = {n: [round(float(v), 2) for v in p] for n, p in model.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="append", required=True, help="a version to measure as name=m3_dir (several allowed)")
    ap.add_argument("--mesh", default="refined.npz", help="mesh file in <m3_dir>/<stem>/; a version name=m3_dir:asm_dir measures "
                                                          "<asm_dir>/<stem>/asm.npz (pose from m3_dir)")
    ap.add_argument("--stems", nargs="*", default=vc.IDS)
    ap.add_argument("--nc", action="store_true", help="measure against the marks_anime_nc set (same lid lines, no crease)")
    ap.add_argument("--out", default=str(vc.OUT / "common_metrics_vroid.json"))
    args = ap.parse_args()
    tpl = load_tpl()
    out = {"frame": "590-px source picture (data/anime_benchmark/refs_anime), distances in px; judge = the hand-annotated marks "
                    "(marks_anime" + ("_nc" if args.nc else "") + ")",
           "line": "VRoid template, our own fitter (rig -> joint -> eye level -> vertex level)", "mesh": args.mesh,
           "fields": FIELDS, "versions": {}, "results": {}}
    for spec in args.version:
        name, d = spec.split("=", 1)
        asm_dir = None
        if ":" in d.replace(":/", "|"):
            d, asm_dir = d.split(":", 1)
        out["versions"][name] = {"m3": d, "asm": asm_dir, "mesh": "asm.npz" if asm_dir else args.mesh}
        for a in args.stems:
            stem = vc.stem_of(a)
            mp = (Path(asm_dir) / stem / "asm.npz") if asm_dir else (Path(d) / stem / args.mesh)
            if not mp.exists():
                print("missing", mp)
                continue
            r = measure(stem, mp, Path(d) / stem / "params.json", tpl, nc=args.nc)
            out["results"].setdefault(vc.aid(stem), {})[name] = r
            print(f"{vc.aid(stem)} {name:8s} corner {r['eye_corner_px']:5.2f}  width L {r['eye_width_px']['L']['model']:.1f}/{r['eye_width_px']['L']['marked']:.1f} "
                  f"R {r['eye_width_px']['R']['model']:.1f}/{r['eye_width_px']['R']['marked']:.1f}  lid {r['lid_line_px']:5.2f}  IoU {r['eye_open_iou']:.3f}  "
                  f"outline {r['face_outline_px']:5.2f}  nose/mouth {r['nose_mouth_px']:5.2f}  cranium {r['cranium_px']}  crown {r['crown_px']:+.1f}", flush=True)
    means = {}
    for name in out["versions"]:
        rows = [v[name] for v in out["results"].values() if name in v]
        if rows:
            means[name] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in
                           ("eye_corner_px", "lid_line_px", "eye_open_iou", "face_outline_px", "nose_mouth_px", "cranium_px")}
            means[name]["crown_abs_px"] = round(float(np.mean([abs(r["crown_px"]) for r in rows])), 2)
            means[name]["eye_width_ratio"] = round(float(np.mean([r["eye_width_px"][s]["ratio"] for r in rows for s in "LR"])), 3)
            means[name]["n"] = len(rows)
    out["means"] = means
    print(json.dumps(means, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("saved", args.out)


if __name__ == "__main__":
    main()
