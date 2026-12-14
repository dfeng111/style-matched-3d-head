"""Statistical shape prior for the M3 fitter: a Gaussian over six frontal 2D face measurements of a population of
anime portraits (28-point landmark model, as in M1).

The measurements are free of scale, translation and roll: iod_w, h_w, eyew_w, eyeh_eyew, tilt_deg,
jaw_w = inter-ocular distance / face width W, eye line-to-chin height / W, eye width / W, eye height /
width, eye tilt in deg, jaw width / W. The fitter penalises the deformed template's Mahalanobis
distance to the prior's centre.

Usage: python module2_vroid_fitter/shape_prior.py build <landmarks.jsonl>  -> outputs/prior/shape_prior.json
       python module2_vroid_fitter/shape_prior.py measure <landmarks28.json>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "outputs" / "prior" / "shape_prior.json"
NAMES = ["iod_w", "h_w", "eyew_w", "eyeh_eyew", "tilt_deg", "jaw_w"]
CONF = 0.5


def measurements_from_landmarks(K, frontal_only=True):
    """Six measurements from a (28, 3) landmark array in image coordinates (y down); None if the face is not
    usable (low confidence, not frontal). Landmarks are roll-normalised about the eye line first.
    """
    K = np.asarray(K, float)
    need = [0, 1, 2, 3, 4, 11, 12, 13, 15, 17, 18, 19, 21, 23]
    if (K[need, 2] < CONF).any():
        return None
    eye_l = K[11:17, :2].mean(0)
    eye_r = K[17:23, :2].mean(0)
    th = math.atan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0])
    c, s = math.cos(-th), math.sin(-th)
    P = K[:, :2] - 0.5 * (eye_l + eye_r)
    P = np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c], 1)
    eye_l, eye_r = P[11:17].mean(0), P[17:23].mean(0)
    W = P[4, 0] - P[0, 0]
    if W <= 1:
        return None
    eye_y = 0.5 * (eye_l[1] + eye_r[1])
    H = P[2, 1] - eye_y
    if H <= 1:
        return None
    nose_off = (P[23, 0] - 0.5 * (P[0, 0] + P[4, 0])) / (0.5 * W)
    if frontal_only and (abs(nose_off) > 0.12 or abs(eye_l[1] - eye_r[1]) > 0.04 * W):
        return None
    o_l, i_l = 0.5 * (P[11] + P[14]), 0.5 * (P[13] + P[16])
    i_r, o_r = 0.5 * (P[17] + P[20]), 0.5 * (P[19] + P[22])
    ew = 0.5 * (abs(i_l[0] - o_l[0]) + abs(o_r[0] - i_r[0]))
    eh = 0.5 * (np.linalg.norm(P[15] - P[12]) + np.linalg.norm(P[21] - P[18]))
    tilt_l = math.degrees(math.atan2(i_l[1] - o_l[1], abs(i_l[0] - o_l[0])))
    tilt_r = math.degrees(math.atan2(i_r[1] - o_r[1], abs(o_r[0] - i_r[0])))
    iod = np.linalg.norm(eye_r - eye_l)
    return {"iod_w": iod / W, "h_w": H / W, "eyew_w": ew / W, "eyeh_eyew": eh / max(ew, 1e-6),
            "tilt_deg": 0.5 * (tilt_l + tilt_r), "jaw_w": (P[3, 0] - P[1, 0]) / W, "nose_off": nose_off}


def build(jsonl_path):
    rows = []
    for line in open(jsonl_path, encoding="utf-8"):
        m = measurements_from_landmarks(json.loads(line)["keypoints"])
        if m:
            rows.append([m[n] for n in NAMES])
    X = np.asarray(rows, float)
    n_raw = len(X)
    med = np.median(X, 0)
    mad = np.median(np.abs(X - med), 0) * 1.4826 + 1e-9
    keep = (np.abs(X - med) <= 3.5 * mad).all(1)
    X = X[keep]
    mean, cov = X.mean(0), np.cov(X.T)
    inv = np.linalg.inv(cov + np.eye(len(NAMES)) * 1e-9)
    center = mean.copy()
    tfile = ROOT / "outputs" / "prior" / "template_measurements.json"
    centre_note = "population mean"
    if tfile.exists():
        tm = json.loads(tfile.read_text())
        for n in ("eyew_w", "eyeh_eyew", "tilt_deg"):
            center[NAMES.index(n)] = tm[n]
        centre_note = "population mean for iod_w / h_w / jaw_w; template default for eyew_w / eyeh_eyew / tilt_deg"
    prior = {"names": NAMES, "mean": mean.tolist(), "center": center.tolist(), "center_note": centre_note,
             "std": X.std(0).tolist(), "cov": cov.tolist(), "inv_cov": inv.tolist(),
             "n_faces": int(n_raw), "n_used": int(len(X)), "percentiles": {n: np.percentile(X[:, i], [5, 25, 50, 75, 95]).round(4).tolist() for i, n in enumerate(NAMES)},
             "source": str(jsonl_path), "frontal_filter": "|nose offset| <= 0.12 half-widths, eye height difference <= 4 % of face width, landmark conf >= 0.5"}
    PRIOR.parent.mkdir(parents=True, exist_ok=True)
    PRIOR.write_text(json.dumps(prior, indent=1))
    print(f"prior from {len(X)} frontal faces (of {n_raw} usable): ")
    for i, n in enumerate(NAMES):
        print(f"  {n:10s} mean {mean[i]:+.3f}  std {X[:, i].std():.3f}  5-95 % {prior['percentiles'][n][0]:+.3f} .. {prior['percentiles'][n][-1]:+.3f}")
    return prior, X


def mahalanobis(m, prior):
    d = np.asarray([m[n] for n in prior["names"]]) - np.asarray(prior.get("center", prior["mean"]))
    return float(d @ np.asarray(prior["inv_cov"]) @ d)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        prior, X = build(sys.argv[2])
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default(size=18)
        tests = {}
        for p in sorted((ROOT / "outputs" / "m1").glob("IMG_*_landmarks28.json")):
            j = json.loads(p.read_text())
            if "keypoints" in j:
                m = measurements_from_landmarks(j["keypoints"], frontal_only=False)
                if m:
                    tests[p.stem.split("_")[1]] = m
        tfile = ROOT / "outputs" / "prior" / "template_measurements.json"
        tmpl = json.loads(tfile.read_text()) if tfile.exists() else None
        Wd, Hd, cols = 520, 260, 3
        sheet = Image.new("RGB", (cols * (Wd + 16), 2 * (Hd + 40)), (246, 245, 241))
        d = ImageDraw.Draw(sheet)
        for i, n in enumerate(NAMES):
            x0, y0 = (i % cols) * (Wd + 16), (i // cols) * (Hd + 40)
            lo, hi = np.percentile(X[:, i], [0.5, 99.5])
            hist, edges = np.histogram(X[:, i], bins=40, range=(lo, hi))
            hmax = max(1, hist.max())
            for b in range(40):
                bx0 = x0 + int(b / 40 * Wd)
                bx1 = x0 + int((b + 1) / 40 * Wd) - 1
                bh = int(hist[b] / hmax * (Hd - 30))
                d.rectangle([bx0, y0 + Hd - bh, bx1, y0 + Hd], fill=(150, 170, 205))
            def px(v):
                return x0 + int(np.clip((v - lo) / max(1e-9, hi - lo), 0, 1) * Wd)
            for s, m in tests.items():
                xx = px(m[n])
                d.line([xx, y0 + Hd - 30, xx, y0 + Hd], fill=(220, 90, 60), width=2)
            if tmpl:
                xx = px(tmpl[n])
                d.line([xx, y0 + 10, xx, y0 + Hd], fill=(30, 30, 30), width=3)
            d.text((x0 + 4, y0 + Hd + 6), f"{n}: mean {prior['mean'][i]:+.3f}  std {prior['std'][i]:.3f}   | black = template default, red = our 20 portraits", fill=(40, 40, 40), font=font)
        fig = ROOT / "outputs" / "figures" / "shape_prior.jpg"
        sheet.save(fig, quality=90)
        print("saved", fig)
        if tests:
            pr = json.loads(PRIOR.read_text())
            print("test portraits Mahalanobis^2 (6 dims; 95 % of the population < 12.6):")
            for s, m in tests.items():
                print(f"  {s}: {mahalanobis(m, pr):6.1f}  nose_off {m['nose_off']:+.2f}")
    elif cmd == "measure":
        j = json.loads(Path(sys.argv[2]).read_text())
        m = measurements_from_landmarks(j["keypoints"], frontal_only=False)
        pr = json.loads(PRIOR.read_text()) if PRIOR.exists() else None
        print(json.dumps(m, indent=1))
        if pr and m:
            print("Mahalanobis^2", round(mahalanobis(m, pr), 2))
