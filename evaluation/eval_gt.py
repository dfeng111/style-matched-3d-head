#!/usr/bin/env python3
"""Ground-truth evaluation: how far is a recovered head from the true 3D head?

VRoid Studio models of PAniC-3D's test split (never used for the depth prior) are rendered by
render_vroid_portrait.py and run through the pipeline; the truth is the same model's head in the template's
vertex order, so the error is a plain per-vertex distance. The template, the fit (canonical.npz) and the
refined head (refined.npz) are aligned to the truth by a similarity (also upright, without rotation) and
scored in mm on the face-skin vertices.

Usage: python evaluation/eval_gt.py [--m3 outputs/eval_gt/m3] [--figure]
Writes: <m3>/eval_gt.json, outputs/figures/eval_gt.jpg (with --figure)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
HEADS = ROOT / "third_party" / "vroid_models" / "heads_test"
GT_META = ROOT / "data" / "eval_gt" / "gt"
M3_DEFAULT = ROOT / "outputs" / "eval_gt" / "m3"
TEMPLATE = ROOT / "outputs" / "template" / "head.npz"
SCALP_FACES = (1064, 1064 + 394)


def similarity(P, Q, rotation=True):
    """Umeyama similarity: s, R, t with Q ~ s R P + t (least squares). rotation=False: scale + translation only."""
    mp, mq = P.mean(0), Q.mean(0)
    X, Y = P - mp, Q - mq
    if rotation:
        U, S, Vt = np.linalg.svd(X.T @ Y)
        D = np.eye(3)
        if np.linalg.det(U @ Vt) < 0:
            D[2, 2] = -1
        R = (U @ D @ Vt).T
        s = (S * np.diag(D)).sum() / (X ** 2).sum()
    else:
        R = np.eye(3)
        s = (X * Y).sum() / (X ** 2).sum()
    t = mq - s * R @ mp
    return s, R, t


def load_template():
    d = np.load(TEMPLATE, allow_pickle=True)
    V, F, part = d["vertices"].astype(np.float64), d["faces"], d["face_part"]
    skin = np.zeros(len(V), bool)
    skin[np.unique(F[part == 0])] = True
    scalp_only = np.zeros(len(V), bool)
    scalp_only[np.unique(F[SCALP_FACES[0]:SCALP_FACES[1]])] = True
    non_scalp = np.zeros(len(V), bool)
    keep = np.ones(len(F), bool)
    keep[SCALP_FACES[0]:SCALP_FACES[1]] = False
    non_scalp[np.unique(F[keep])] = True
    scalp_only &= ~non_scalp
    names = list(d["landmark_names"])
    L = d["landmark_xyz"]
    nearest = lambda p: int(np.argmin(np.linalg.norm(V - p, axis=1)))   # noqa: E731
    lm_idx = {"nose": nearest(L[names.index("nose")]), "chin": nearest(L[names.index("chin")])}
    rims = {"eye_l": d["eye_rim_xneg"], "eye_r": d["eye_rim_xpos"]}
    return V, F, part, skin & ~scalp_only, lm_idx, rims


def errors(C, G, mask, lm_idx, rims, rotation=True):
    """Align candidate C to truth G on the `mask` vertices and return the metrics in mm (G in metres):
    mean and 90th-percentile distance, xy and z rms, landmark and eye-centre errors, per-vertex
    distances; also returns the aligned vertices.
    """
    ok = mask & np.isfinite(G).all(1)
    s, R, t = similarity(C[ok], G[ok], rotation)
    A = (s * (R @ C.T)).T + t
    d = np.linalg.norm(A[ok] - G[ok], axis=1) * 1000
    dxy = np.linalg.norm(A[ok, :2] - G[ok, :2], axis=1) * 1000
    dz = np.abs(A[ok, 2] - G[ok, 2]) * 1000
    out = {"mean_mm": float(d.mean()), "p90_mm": float(np.percentile(d, 90)), "xy_rms_mm": float(np.sqrt((dxy ** 2).mean())),
           "z_rms_mm": float(np.sqrt((dz ** 2).mean()))}
    for k, i in lm_idx.items():
        out[f"{k}_mm"] = float(np.linalg.norm(A[i] - G[i]) * 1000) if np.isfinite(G[i]).all() else None
    for k, idx in rims.items():
        if np.isfinite(G[idx]).all():
            out[f"{k}_mm"] = float(np.linalg.norm(A[idx].mean(0) - G[idx].mean(0)) * 1000)
    out["per_vertex_mm"] = np.full(len(C), np.nan)
    out["per_vertex_mm"][ok] = d
    return out, A


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m3", type=Path, default=M3_DEFAULT)
    ap.add_argument("--gt-dir", type=Path, default=GT_META, help="camera / yaw metadata of the renders (data/eval_gt/gt)")
    ap.add_argument("--figure", action="store_true")
    args = ap.parse_args()
    Vt, F, part, mask, lm_idx, rims = load_template()
    rows = []
    for pj in sorted(args.m3.glob("*/params.json")):
        stem = pj.parent.name
        meta_p = args.gt_dir / f"{stem}.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        gt_p = HEADS / f"{meta['model_id']}.npz"
        if not gt_p.exists():
            continue
        G = np.load(gt_p, allow_pickle=True)["vertices"].astype(np.float64)
        params = json.loads(pj.read_text())
        cands = {"template": Vt}
        cnp = pj.parent / "canonical.npz"
        if cnp.exists():
            cands["fit"] = np.load(cnp, allow_pickle=True)["vertices"].astype(np.float64)
        rnp = pj.parent / "refined.npz"
        if rnp.exists():
            cands["refined"] = np.load(rnp, allow_pickle=True)["vertices"].astype(np.float64)
        row = {"stem": stem, "model_id": meta["model_id"], "yaw_gt": meta["yaw_deg"],
               "yaw_fit": params.get("pose_deg", {}).get("yaw"), "pitch_fit": params.get("pose_deg", {}).get("pitch"),
               "depth_prior_score": params.get("depth_prior_score"), "cands": {}}
        for name, C in cands.items():
            e_rot, _ = errors(C, G, mask, lm_idx, rims, rotation=True)
            e_up, _ = errors(C, G, mask, lm_idx, rims, rotation=False)
            pv = e_rot.pop("per_vertex_mm")
            e_up.pop("per_vertex_mm")
            row["cands"][name] = {"aligned": e_rot, "upright": e_up}
            row.setdefault("_pv", {})[name] = pv
        rows.append(row)
    if not rows:
        sys.exit(f"no evaluated portraits under {args.m3}")

    def agg(name, frame, key):
        vals = [r["cands"][name][frame][key] for r in rows if name in r["cands"] and r["cands"][name][frame].get(key) is not None]
        return round(float(np.mean(vals)), 2) if vals else None
    names = ["template", "fit", "refined"]
    keys = ["mean_mm", "p90_mm", "xy_rms_mm", "z_rms_mm", "nose_mm", "chin_mm", "eye_l_mm", "eye_r_mm"]
    summary = {"n_portraits": len(rows), "n_models": len({r["model_id"] for r in rows}),
               "by_candidate": {n: {fr: {k: agg(n, fr, k) for k in keys} for fr in ("aligned", "upright")} for n in names},
               "by_yaw": {}}
    for yaw in sorted({r["yaw_gt"] for r in rows}):
        sel = [r for r in rows if r["yaw_gt"] == yaw]
        summary["by_yaw"][str(yaw)] = {n: round(float(np.mean([r["cands"][n]["aligned"]["mean_mm"] for r in sel if n in r["cands"]])), 2)
                                       for n in names if any(n in r["cands"] for r in sel)}
        yaw_err = [abs(r["yaw_fit"] - yaw) for r in sel if r["yaw_fit"] is not None]
        summary["by_yaw"][str(yaw)]["yaw_abs_err_deg"] = round(float(np.mean(yaw_err)), 1) if yaw_err else None
        summary["by_yaw"][str(yaw)]["n"] = len(sel)
    summary["rows"] = [{k: v for k, v in r.items() if k != "_pv"} for r in rows]
    out = args.m3 / "eval_gt.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"{len(rows)} portraits of {summary['n_models']} test-split models")
    print(f"{'candidate':10s} {'mean mm':>8s} {'p90 mm':>7s} {'xy rms':>7s} {'z rms':>6s} {'nose':>6s} {'chin':>6s} {'eyes':>6s} | upright mean")
    for n in names:
        a, u = summary["by_candidate"][n]["aligned"], summary["by_candidate"][n]["upright"]
        if a["mean_mm"] is None:
            continue
        eyes = np.mean([v for v in (a["eye_l_mm"], a["eye_r_mm"]) if v is not None])
        print(f"{n:10s} {a['mean_mm']:8.2f} {a['p90_mm']:7.2f} {a['xy_rms_mm']:7.2f} {a['z_rms_mm']:6.2f} {a['nose_mm']:6.2f} {a['chin_mm']:6.2f} {eyes:6.2f} | {u['mean_mm']:.2f}")
    for yaw, v in summary["by_yaw"].items():
        print(f"yaw {yaw}: " + ", ".join(f"{k} {val}" for k, val in v.items()))
    print("saved", out)

    if args.figure:
        figure(rows, Vt, F, part)


def figure(rows, Vt, F, part):
    """Sheet outputs/figures/eval_gt.jpg: for up to eight portraits, the rendered portrait,
    the truth, the template, the fit and the refined head (front views, error-coloured:
    white 0 -> red 6 mm), with the numbers.
    """
    import trimesh
    from PIL import Image, ImageDraw, ImageFont
    from render_mesh import VIEWS, render
    font = ImageFont.load_default(size=18)
    S = 230
    pick = [r for r in rows if r["yaw_gt"] == 0][:8] or rows[:8]
    cols = ["portrait", "truth", "template", "fit", "refined"]
    sheet = Image.new("RGB", (len(cols) * (S + 6) + 6, len(pick) * (S + 30) + 40), (246, 245, 241))
    d = ImageDraw.Draw(sheet)

    def shot(V, pv=None):
        V = np.asarray(V, np.float64)
        ok = np.isfinite(V).all(1)
        Vc = V.copy()
        Vc[~ok] = V[ok].mean(0)
        c = 0.5 * (Vc[ok].min(0) + Vc[ok].max(0))
        sc = 1.0 / (Vc[ok].max(0) - Vc[ok].min(0)).max()
        m = trimesh.Trimesh((Vc - c) * sc, F, process=False)
        colors = None
        if pv is not None:
            e = np.nan_to_num(pv, nan=0.0)
            fe = e[F].mean(1)
            t = np.clip(fe / 6.0, 0, 1)[:, None]
            colors = (np.array([[236, 214, 198]]) * (1 - t) + np.array([[220, 40, 40]]) * t).astype(np.uint8)
        return render(m, *VIEWS["-z"], size=S, face_colors=colors, smooth=True, ss=2, bg=(236, 235, 228))[0]

    for i, r in enumerate(pick):
        y = 6 + i * (S + 30)
        img_p = ROOT / "data" / "eval_gt" / "images" / f"{r['stem']}.png"
        if img_p.exists():
            sheet.paste(Image.open(img_p).convert("RGB").resize((S, S), Image.LANCZOS), (6, y))
        G = np.load(HEADS / f"{r['model_id']}.npz", allow_pickle=True)["vertices"].astype(np.float64)
        sheet.paste(shot(G), (6 + (S + 6), y))
        for k, name in enumerate(["template", "fit", "refined"]):
            if name not in r["cands"]:
                continue
            path = {"template": None, "fit": M3_DEFAULT / r["stem"] / "canonical.npz", "refined": M3_DEFAULT / r["stem"] / "refined.npz"}[name]
            V = Vt if path is None else np.load(path, allow_pickle=True)["vertices"].astype(np.float64)
            sheet.paste(shot(V, r["_pv"][name]), (6 + (k + 2) * (S + 6), y))
            e = r["cands"][name]["aligned"]
            d.text((6 + (k + 2) * (S + 6), y + S + 4), f"{name}: {e['mean_mm']:.1f} mm, z {e['z_rms_mm']:.1f}", fill=(40, 40, 40), font=font)
        d.text((6, y + S + 4), f"{r['model_id'][:10]}  yaw {r['yaw_gt']:.0f} -> fit {r['yaw_fit']:+.0f}" if r["yaw_fit"] is not None else r["model_id"][:12], fill=(40, 40, 40), font=font)
    d.text((6, len(pick) * (S + 30) + 14), "truth = the VRoid model's own head; error-coloured heads: white 0 mm -> red 6 mm per-vertex distance after similarity alignment",
           fill=(40, 40, 40), font=font)
    out = ROOT / "outputs" / "figures" / "eval_gt.jpg"
    sheet.save(out, quality=90)
    print("saved", out)


if __name__ == "__main__":
    main()
