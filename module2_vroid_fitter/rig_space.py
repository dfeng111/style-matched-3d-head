"""The rig level's shape space: principal directions of VRoid Hub heads, skin vertices only.

A PCA over the skin vertices of the extracted VRoid heads (vroid_extract_heads.py, the template's vertex
order), each head aligned to the template by translation and uniform scale on the always-present skin core
(everything but the scalp cap; missing caps are imputed by the PCA itself). Coefficients are in sigma units of
the population; the template's own coefficients are stored.

Usage: python module2_vroid_fitter/rig_space.py build [--k 40]   -> outputs/prior/rig_space.npz + rig_space.json
       python module2_vroid_fitter/rig_space.py figure [--n 8]   -> outputs/figures/rig_space.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
from vroid_prior import SCALP_FACES, fit_pca  # noqa: E402

HEADS = ROOT / "third_party" / "vroid_models" / "heads"
TEMPLATE = ROOT / "outputs" / "template" / "head.npz"
OUT_NPZ = ROOT / "outputs" / "prior" / "rig_space.npz"
OUT_JSON = ROOT / "outputs" / "prior" / "rig_space.json"
FIG = ROOT / "outputs" / "figures" / "rig_space.jpg"


def template_parts():
    d = np.load(TEMPLATE, allow_pickle=True)
    V, F, part = d["vertices"].astype(np.float64), d["faces"], d["face_part"]
    skin_idx = np.unique(F[part == 0])
    scalp_v = np.unique(F[SCALP_FACES[0]:SCALP_FACES[1]])
    core_mask = ~np.isin(skin_idx, scalp_v)
    return V, F, part, skin_idx, core_mask


def align(V, skin_idx, core_mask, rms_ref):
    S = V[skin_idx]
    c = S[core_mask].mean(0)
    r = np.sqrt(((S[core_mask] - c) ** 2).sum(1).mean())
    return (S - c) * (rms_ref / r)


def build(args):
    V, F, part, skin_idx, core_mask = template_parts()
    St = V[skin_idx]
    ct = St[core_mask].mean(0)
    rms_ref = float(np.sqrt(((St[core_mask] - ct) ** 2).sum(1).mean()))
    Xt = align(V, skin_idx, core_mask, rms_ref).ravel()
    ids, X = [], []
    for p in sorted(Path(args.heads).glob("*.npz")):
        d = np.load(p, allow_pickle=True)
        Vh = d["vertices"].astype(np.float64)
        valid = d["valid"] if "valid" in d.files else np.isfinite(Vh).all(1)
        vs = valid[skin_idx]
        if not vs[core_mask].all():
            continue
        A = align(np.where(valid[:, None], Vh, 0.0), skin_idx, core_mask, rms_ref)
        A[~vs] = np.nan
        ids.append(p.stem)
        X.append(A.ravel())
    X = np.array(X)
    n = len(X)
    if n < 10:
        raise SystemExit(f"only {n} heads in {args.heads}")
    mu, comps, lam, Xf = fit_pca(X, args.k_impute)
    k = int(min(args.k, n - 1))
    sd = np.sqrt(lam[:k])
    explained = float(lam[:k].sum() / lam.sum())
    c_tpl = ((Xt - mu) @ comps[:k].T) / sd
    coeffs = ((Xf - mu) @ comps[:k].T) / sd
    resid_tpl = float(np.sqrt(((Xt - mu - (c_tpl * sd) @ comps[:k]) ** 2).reshape(-1, 3).sum(1).mean()))
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, mean=mu.reshape(-1, 3).astype(np.float32), components=comps[:k].reshape(k, -1, 3).astype(np.float32),
                        sd=sd.astype(np.float32), lam=lam.astype(np.float64), skin_idx=skin_idx.astype(np.int64),
                        core_mask=core_mask, rms_ref=rms_ref, c_tpl=c_tpl.astype(np.float32), ids=np.array(ids), n_heads=n, k=k)
    summary = {"n_heads": n, "k": k, "explained_at_k": round(explained, 4),
               "explained_first_10": [round(float(v), 4) for v in (lam[:10] / lam.sum())],
               "sd_first_10_mm": [round(float(v) * 240.6 / 1.0, 2) for v in sd[:10]],
               "template_coefficients_sigma": [round(float(v), 2) for v in c_tpl[:10]],
               "template_norm_sigma": round(float(np.sqrt((c_tpl ** 2).sum())), 2),
               "population_norm_sigma_median": round(float(np.median(np.sqrt((coeffs ** 2).sum(1)))), 2),
               "template_residual_outside_space": round(resid_tpl, 5), "heads": str(args.heads)}
    OUT_JSON.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("saved", OUT_NPZ)
    return summary


def figure(args):
    import trimesh
    from PIL import Image, ImageDraw
    from render_mesh import VIEWS, normalise, render
    d = np.load(OUT_NPZ, allow_pickle=True)
    V, F, part, skin_idx, _ = template_parts()
    comps, sd, k = d["components"], d["sd"], int(d["k"])
    other = np.setdiff1d(np.arange(len(V)), skin_idx)
    near = np.argmin(np.linalg.norm(V[other][:, None] - V[skin_idx][None], axis=2), axis=1)
    n = min(args.n, k)
    S, gap = 224, 6
    cols = [-3.0, 0.0, 3.0]
    fig = Image.new("RGB", (n * (2 * S + 3 * gap) + gap, len(cols) * (S + gap) + 30), (246, 245, 241))
    dr = ImageDraw.Draw(fig)
    dr.text((6, 6), f"rig space: PC1..{n} at -3 / 0 / +3 sigma (rows), front and side (columns), {int(d['n_heads'])} VRoid Hub heads, {k} components", fill=(40, 40, 40))
    for j in range(n):
        for i, a in enumerate(cols):
            Vd = V.copy()
            D = comps[j] * sd[j] * a
            Vd[skin_idx] += D
            Vd[other] += D[near]
            m = normalise(trimesh.Trimesh(Vd, F, process=False))
            x0 = gap + j * (2 * S + 3 * gap)
            y0 = 30 + i * (S + gap)
            fig.paste(render(m, *VIEWS["-z"], size=S, smooth=True)[0], (x0, y0))
            fig.paste(render(m, *VIEWS["+x"], size=S, smooth=True)[0], (x0 + S + gap, y0))
        dr.text((gap + j * (2 * S + 3 * gap) + 4, 18), f"PC{j + 1}  sd {float(sd[j]):.4f}", fill=(40, 40, 40))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.save(FIG, quality=90)
    print("saved", FIG)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--heads", type=Path, default=HEADS)
    b.add_argument("--k", type=int, default=40)
    b.add_argument("--k-impute", type=int, default=20)
    f = sub.add_parser("figure")
    f.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    (build if args.cmd == "build" else figure)(args)


if __name__ == "__main__":
    main()
