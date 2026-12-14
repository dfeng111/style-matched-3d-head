"""VRoid head population model: PCA over VRoid Studio heads in the template's vertex order, and a
depth-given-frontal conditional prior built on it.

The prior term is the Mahalanobis distance of the actual z from E[z | x, y] under Cov[z | x, y] of a
probabilistic PCA model (Tipping & Bishop 1999). Heads are aligned by translation and uniform scale on the
core (non-scalp) vertices; held-out models give the noise level.

Reads third_party/vroid_models/heads/<id>.npz (from module2_vroid_fitter/vroid_extract_heads.py).
Usage: python module2_vroid_fitter/vroid_prior.py build | figure
Writes outputs/prior/vroid_pca.npz + .json (build), outputs/figures/vroid_prior.jpg (figure).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]

ROOT = Path(__file__).resolve().parents[1]
HEADS = ROOT / "third_party" / "vroid_models" / "heads"
TEMPLATE = ROOT / "outputs" / "template" / "head.npz"
OUT_NPZ = ROOT / "outputs" / "prior" / "vroid_pca.npz"
OUT_JSON = ROOT / "outputs" / "prior" / "vroid_pca.json"
FIG = ROOT / "outputs" / "figures" / "vroid_prior.jpg"
SCALP_FACES = (1064, 1064 + 394)


def load_template():
    d = np.load(TEMPLATE, allow_pickle=True)
    V, F = d["vertices"].astype(np.float64), d["faces"].astype(np.int64)
    non_scalp = np.ones(len(F), bool)
    non_scalp[SCALP_FACES[0]:SCALP_FACES[1]] = False
    core = np.zeros(len(V), bool)
    core[np.unique(F[non_scalp])] = True
    return V, F, core


def align(V: np.ndarray, core: np.ndarray, rms_ref: float):
    """Translation + uniform scale from the core vertices: centroid 0, RMS radius rms_ref; NaNs pass through.
    Returns (aligned V, centroid, scale).
    """
    c = V[core].mean(0)
    r = np.sqrt(((V[core] - c) ** 2).sum(1).mean())
    s = rms_ref / r
    return (V - c) * s, c, s


def load_heads(heads_dir: Path, core: np.ndarray, rms_ref: float):
    ids, X, heights, valid_all = [], [], [], []
    for p in sorted(heads_dir.glob("*.npz")):
        d = np.load(p, allow_pickle=True)
        V = d["vertices"].astype(np.float64)
        valid = d["valid"] if "valid" in d.files else np.isfinite(V).all(1)
        if not valid[core].all():
            continue
        Va, _, _ = align(V, core, rms_ref)
        Va[~valid] = np.nan
        ids.append(p.stem)
        X.append(Va.ravel())
        heights.append(float(d["head_height_m"]))
        valid_all.append(valid)
    return ids, np.array(X), np.array(heights), np.array(valid_all)


def fit_pca(X: np.ndarray, k_impute: int, iters: int = 30):
    """PCA with missing entries (NaN) imputed by the model itself (EM-style). Returns mu, comps [D,D'], lam, Xf."""
    miss = np.isnan(X)
    Xf = X.copy()
    mu = np.nanmean(X, 0)
    Xf[miss] = mu[np.where(miss)[1]]
    n = len(X)
    for _ in range(iters if miss.any() else 1):
        mu = Xf.mean(0)
        Xc = Xf - mu
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        lam = S ** 2 / max(n - 1, 1)
        comps = Vt[:k_impute]
        R = mu + (Xc @ comps.T) @ comps
        if not miss.any():
            break
        delta = np.abs(R[miss] - Xf[miss]).max()
        Xf[miss] = R[miss]
        if delta < 1e-7:
            break
    mu = Xf.mean(0)
    U, S, Vt = np.linalg.svd(Xf - mu, full_matrices=False)
    lam = S ** 2 / max(n - 1, 1)
    return mu, Vt, lam, Xf


class PPCA:
    """Probabilistic PCA with partial observations; coordinates are flattened [V*3] in (x, y, z) order."""

    def __init__(self, mu: np.ndarray, comps: np.ndarray, lam: np.ndarray, k: int, sigma2: float):
        self.mu, self.k, self.sigma2 = mu, k, float(sigma2)
        self.comps = comps[:k]
        self.W = (self.comps * np.sqrt(np.maximum(lam[:k] - sigma2, 1e-12))[:, None]).T

    def posterior(self, x: np.ndarray, obs: np.ndarray):
        Wo = self.W[obs]
        M = self.sigma2 * np.eye(self.k) + Wo.T @ Wo
        L = np.linalg.cholesky(M)
        c = np.linalg.solve(M, Wo.T @ (x[obs] - self.mu[obs]))
        return c, L

    def conditional(self, x: np.ndarray, obs: np.ndarray, hid: np.ndarray):
        """E[h | o], the residual of the actual h, and its squared Mahalanobis distance under Cov[h | o]."""
        c, L = self.posterior(x, obs)
        mean_h = self.mu[hid] + self.W[hid] @ c
        r = x[hid] - mean_h
        A = np.linalg.solve(L, self.W[hid].T).T
        B = np.eye(self.k) + A.T @ A
        t = A.T @ r
        m2 = (r @ r - t @ np.linalg.solve(B, t)) / self.sigma2
        return mean_h, r, float(m2)


def xy_z_masks(n_vert: int, valid: np.ndarray | None = None):
    """Observed = x, y of valid vertices; hidden = z of valid vertices (flattened [V*3] masks)."""
    v = np.ones(n_vert, bool) if valid is None else valid
    obs = np.zeros((n_vert, 3), bool)
    hid = np.zeros((n_vert, 3), bool)
    obs[v, :2] = True
    hid[v, 2] = True
    return obs.ravel(), hid.ravel()


class DepthPrior:
    """The saved model, with the two calls the fitter needs: align a canonical head, score its depth."""

    def __init__(self, path: Path = OUT_NPZ):
        d = np.load(path, allow_pickle=True)
        self.mu, self.comps, self.lam = d["mean"].ravel(), d["components"], d["lam"]
        self.k, self.sigma2 = int(d["k"]), float(d["sigma2"])
        self.core, self.rms_ref = d["core"], float(d["rms_ref"])
        self.m2_ref = float(d["m2_ref"])
        self.n_vert = len(self.core)
        self.model = PPCA(self.mu, self.comps, self.lam, self.k, self.sigma2)
        self.obs, self.hid = xy_z_masks(self.n_vert)

    def align(self, V):
        return align(np.asarray(V, np.float64), self.core, self.rms_ref)[0]

    def depth_score(self, V_canonical):
        """Return (score, z_expected [V], z_residual [V]) for a head in the template frame; score is about 1 for
        a head as plausible as a held-out VRoid head, larger for depth that does not fit the frontal shape.
        """
        x = self.align(V_canonical).ravel()
        mean_h, r, m2 = self.model.conditional(x, self.obs, self.hid)
        return m2 / self.hid.sum() / self.m2_ref, mean_h, r


class TorchDepthPrior:
    """The same depth-given-frontal score as DepthPrior in torch, for the fitter and the vertex level. The
    observed / hidden split never changes (x, y observed, z hidden), so every matrix of the PPCA conditional
    is a constant; score(V) is about 1 for a head as plausible as a held-out VRoid head.
    """

    def __init__(self, path: Path = OUT_NPZ, device="cpu", dtype=None):
        import torch
        dtype = dtype or torch.float32
        d = np.load(path, allow_pickle=True)
        mu, comps, lam = d["mean"].reshape(-1, 3).astype(np.float64), d["components"].astype(np.float64), d["lam"]
        k, sigma2 = int(d["k"]), float(d["sigma2"])
        W = (comps[:k] * np.sqrt(np.maximum(lam[:k] - sigma2, 1e-12))[:, None]).T.reshape(-1, 3, k)
        Wo, Wh = W[:, :2, :].reshape(-1, k), W[:, 2, :]
        M = sigma2 * np.eye(k) + Wo.T @ Wo
        L = np.linalg.cholesky(M)
        A = np.linalg.solve(L, Wh.T).T
        B = np.eye(k) + A.T @ A
        t = lambda a: torch.tensor(np.asarray(a), dtype=dtype, device=device)   # noqa: E731
        self.n_vert, self.k, self.sigma2 = len(mu), k, sigma2
        self.rms_ref, self.m2_ref = float(d["rms_ref"]), float(d["m2_ref"])
        self.core = torch.tensor(d["core"], device=device)
        self.mu_o, self.mu_h = t(mu[:, :2].reshape(-1)), t(mu[:, 2])
        self.P = t(np.linalg.solve(M, Wo.T))
        self.Wh, self.A, self.Binv = t(Wh), t(A), t(np.linalg.inv(B))

    def align(self, V):
        c = V[self.core].mean(0)
        r = ((V[self.core] - c) ** 2).sum(1).mean().sqrt()
        return (V - c) * (self.rms_ref / r)

    def score(self, V):
        """V [n_vert, 3] canonical head (any translation / scale). Returns (score, E[z|xy], z residual)."""
        X = self.align(V)
        o = X[:, :2].reshape(-1) - self.mu_o
        c = self.P @ o
        mean_h = self.mu_h + self.Wh @ c
        r = X[:, 2] - mean_h
        tt = self.A.T @ r
        m2 = (r @ r - tt @ (self.Binv @ tt)) / self.sigma2
        return m2 / (self.n_vert * self.m2_ref), mean_h, r


def choose_k(lam: np.ndarray, target: float, cap: int) -> int:
    cum = np.cumsum(lam) / lam.sum()
    return int(min(cap, np.searchsorted(cum, target) + 1))


def holdout_split(ids, frac, seed):
    rng = np.random.default_rng(seed)
    test = rng.random(len(ids)) < frac
    if test.sum() < 5:
        test[:5] = True
    return ~test, test


def build(args) -> dict:
    Vt, F, core = load_template()
    rms_ref = float(np.sqrt(((Vt[core] - Vt[core].mean(0)) ** 2).sum(1).mean()))
    ids, X, heights, valid = load_heads(args.heads, core, rms_ref)
    n, D = X.shape
    n_vert = D // 3
    if n < 20:
        raise SystemExit(f"only {n} heads in {args.heads}")
    train, test = holdout_split(ids, args.holdout, args.seed)
    print(f"{n} heads ({train.sum()} train / {test.sum()} held out), {n_vert} vertices, "
          f"{int((~valid.all(1)).sum())} without scalp (imputed); median head height {np.median(heights) * 1000:.0f} mm")

    mu, comps, lam, _ = fit_pca(X[train], k_impute=args.k_impute)
    k = args.k or choose_k(lam, args.explained, cap=min(60, train.sum() - 2))
    cum = float(np.cumsum(lam)[k - 1] / lam.sum())
    res = []
    for i in np.where(test)[0]:
        o = ~np.isnan(X[i])
        A = comps[:k][:, o].T
        c, *_ = np.linalg.lstsq(A, X[i, o] - mu[o], rcond=None)
        res.append(((X[i, o] - mu[o]) - A @ c) ** 2)
    sigma2 = float(np.concatenate(res).mean())
    model = PPCA(mu, comps, lam, k, sigma2)
    err_cond, err_base, m2_norm, m2_flat, m2_fat = [], [], [], [], []
    for i in np.where(test)[0]:
        obs, hid = xy_z_masks(n_vert, valid[i])
        mean_h, r, m2 = model.conditional(X[i], obs, hid)
        err_cond.append(np.sqrt((r ** 2).mean()))
        err_base.append(np.sqrt(((X[i, hid] - mu[hid]) ** 2).mean()))
        m2_norm.append(m2 / hid.sum())
        for fac, store in ((0.7, m2_flat), (1.3, m2_fat)):
            Xi = X[i].copy().reshape(-1, 3)
            Xi[:, 2] = Xi[:, 2] * fac
            store.append(model.conditional(Xi.ravel(), obs, hid)[2] / hid.sum())
    mm = float(np.median(heights)) * 1000.0
    m2_ref = float(np.median(m2_norm))
    summary = {
        "n_heads": int(n), "n_train": int(train.sum()), "n_test": int(test.sum()), "n_vertices": int(n_vert),
        "n_scalp_imputed": int((~valid.all(1)).sum()), "k": int(k), "explained_at_k": round(cum, 4),
        "explained_first_10": [round(float(v), 4) for v in (lam / lam.sum())[:10]],
        "sigma2": sigma2, "sigma_mm": round(float(np.sqrt(sigma2)) * mm, 2),
        "holdout_depth_rms_mm": {"conditional": round(float(np.mean(err_cond)) * mm, 2),
                                 "mean_baseline": round(float(np.mean(err_base)) * mm, 2)},
        "holdout_depth_rms_units": {"conditional": float(np.mean(err_cond)), "mean_baseline": float(np.mean(err_base))},
        "m2_per_dim_holdout_median": m2_ref,
        "score_median": {"heldout": 1.0,
                         "z_x0.7": round(float(np.median(m2_flat)) / m2_ref, 2),
                         "z_x1.3": round(float(np.median(m2_fat)) / m2_ref, 2)},
        "median_head_height_mm": round(mm, 1), "rms_ref": rms_ref,
    }
    mu_all, comps_all, lam_all, Xf = fit_pca(X, k_impute=k)
    tpl_aligned = align(Vt, core, rms_ref)[0].ravel()
    model_all = PPCA(mu_all, comps_all, lam_all, k, sigma2)
    obs, hid = xy_z_masks(n_vert)
    _, _, m2_tpl = model_all.conditional(tpl_aligned, obs, hid)
    summary["template_score"] = round(m2_tpl / hid.sum() / m2_ref, 2)
    coeff_tpl = model_all.posterior(tpl_aligned, np.ones(D, bool))[0]
    summary["template_coefficients_sigma"] = [round(float(c / np.sqrt(max(lam_all[j] - sigma2, 1e-12))), 2)
                                              for j, c in enumerate(coeff_tpl[:6])]
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, mean=mu_all.reshape(-1, 3).astype(np.float32),
                        components=comps_all[:max(k, 10)].astype(np.float32), lam=lam_all.astype(np.float64),
                        k=k, sigma2=sigma2, core=core, rms_ref=rms_ref, m2_ref=m2_ref,
                        faces=F.astype(np.int64), ids=np.array(ids), n_heads=n)
    OUT_JSON.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("saved", OUT_NPZ)
    return summary


def figure(args):
    import trimesh
    from PIL import Image, ImageDraw, ImageFont
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / _d) for _d in ("module1_perception", "module2_vroid_fitter", "module3_vroid_rig", "module4_skin_bake", "evaluation") if str(Path(__file__).resolve().parents[1] / _d) not in sys.path]
    from render_mesh import VIEWS, render

    d = np.load(OUT_NPZ, allow_pickle=True)
    summary = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    mu, comps, lam, F = d["mean"].astype(np.float64), d["components"].astype(np.float64), d["lam"], d["faces"]
    sd = np.sqrt(lam)
    S = 230
    font = ImageFont.load_default(size=18)
    bbc = 0.5 * (mu.min(0) + mu.max(0))
    scale = 1.0 / (mu.max(0) - mu.min(0)).max()

    def shot(V, view):
        m = trimesh.Trimesh((V - bbc) * scale, F, process=False)
        return render(m, *VIEWS[view], size=S, smooth=True, ss=2, bg=(236, 235, 228))[0]

    n_c = args.n_components
    cols = [("mean", mu)]
    for j in range(n_c):
        for sgn in (-2, 2):
            cols.append((f"PC{j + 1} {sgn:+d} sd", mu + sgn * sd[j] * comps[j].reshape(-1, 3)))
    W = len(cols) * (S + 6) + 6
    sheet = Image.new("RGB", (W, 2 * (S + 6) + 84 + 300), (246, 245, 241))
    dr = ImageDraw.Draw(sheet)
    for i, (label, V) in enumerate(cols):
        x0 = 6 + i * (S + 6)
        sheet.paste(shot(V, "-z"), (x0, 30))
        sheet.paste(shot(V, "+x"), (x0, 30 + S + 6))
        dr.text((x0 + 4, 6), label, fill=(40, 40, 40), font=font)
    dr.text((6, 2 * (S + 6) + 34),
            f"VRoid Studio female heads in the template's vertex order: {summary['n_heads']} models "
            f"(PAniC-3D train split, {summary['n_scalp_imputed']} with the scalp cap imputed), {summary['n_vertices']} vertices; "
            f"PCA with K = {summary['k']} components explains {100 * summary['explained_at_k']:.0f} % of the variance.\n"
            f"Rows: front and side view of the mean and of each component at -2 / +2 standard deviations.  "
            f"Depth given the frontal shape on {summary['n_test']} held-out heads: RMS "
            f"{summary['holdout_depth_rms_mm']['conditional']} mm against {summary['holdout_depth_rms_mm']['mean_baseline']} mm "
            f"from the mean depth; a head flattened to 0.7x its depth scores {summary['score_median']['z_x0.7']:.0f}x "
            f"and one inflated to 1.3x scores {summary['score_median']['z_x1.3']:.0f}x a held-out head.",
            fill=(40, 40, 40), font=font)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(W / 100, 2.6), dpi=100)
        cum = np.cumsum(lam) / lam.sum()
        n_show = min(60, len(cum))
        ax[0].plot(np.arange(1, n_show + 1), 100 * cum[:n_show], "-o", ms=3)
        ax[0].axvline(summary["k"], color="grey", ls="--", lw=1)
        ax[0].set_xlabel("components"); ax[0].set_ylabel("explained variance %"); ax[0].set_ylim(0, 101)
        ax[0].set_title("scree (all heads)")
        frac = lam[:10] / lam.sum() * 100
        ax[1].bar(np.arange(1, 11), frac)
        ax[1].set_xlabel("component"); ax[1].set_ylabel("variance %"); ax[1].set_title("first ten components")
        fig.tight_layout()
        tmp = FIG.with_suffix(".plots.png")
        fig.savefig(tmp)
        plt.close(fig)
        plots = Image.open(tmp).convert("RGB")
        sheet.paste(plots, (0, 2 * (S + 6) + 84))
        tmp.unlink()
    except ImportError:
        pass
    FIG.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(FIG, quality=90)
    print("saved", FIG)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--heads", type=Path, default=HEADS)
    b.add_argument("--k", type=int, default=0, help="number of PCA components (0 = chosen from --explained)")
    b.add_argument("--explained", type=float, default=0.95)
    b.add_argument("--k-impute", type=int, default=20)
    b.add_argument("--holdout", type=float, default=0.2)
    b.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("figure")
    f.add_argument("--n-components", type=int, default=3)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)
    else:
        figure(args)


if __name__ == "__main__":
    main()
