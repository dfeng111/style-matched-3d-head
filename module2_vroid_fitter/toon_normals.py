"""Toon-render normal estimator: a small U-Net trained on VRoid renders with true normals.
Model: U-Net with an ImageNet-pretrained ResNet-34 encoder (torchvision), 3-channel output normalised to unit
  vectors (x right, y up, z toward the viewer).
Loss: 1 - cos inside the mask; augmentation: flip, random scale / crop, colour jitter, grey-scale, blur; input
  at --size, prediction upsampled to the image size.
Usage: python module2_vroid_fitter/toon_normals.py train | eval | predict <stem> ... | predict --all
  train: data/toon_normals/{train,test} -> outputs/toon_normals/model.pt; eval: angular error on the test split, per style
  predict: outputs/m1/<stem>_normals_toon.npy / .png / .json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "toon_normals"
OUT = ROOT / "outputs" / "toon_normals"
M1 = ROOT / "outputs" / "m1"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
dev = "cuda" if torch.cuda.is_available() else "cpu"


class Up(nn.Module):
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c_in + c_skip, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                                  nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = Fn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class NormalUNet(nn.Module):
    """ResNet-34 encoder (ImageNet weights), U-Net decoder, unit-normal output."""

    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 64)
        self.u0 = Up(64, 0, 32)
        self.head = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.l1(self.pool(s0))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.u4(e4, e3)
        d = self.u3(d, e2)
        d = self.u2(d, e1)
        d = self.u1(d, s0)
        d = self.u0(d, None)
        n = self.head(d)
        return Fn.normalize(n, dim=1)


def list_split(split):
    d = DATA / split
    return sorted(p for p in d.glob("*.png") if not p.name.endswith("_m.png"))


class ToonNormals(torch.utils.data.Dataset):
    def __init__(self, split, size=512, train=True):
        self.items = list_split(split)
        self.size, self.train = size, train
        meta = {}
        mp = DATA / split / "meta.jsonl"
        if mp.exists():
            for line in mp.read_text().splitlines():
                m = json.loads(line)
                meta[m["name"]] = m
        self.meta = meta

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        name = p.stem
        img = Image.open(p).convert("RGB")
        n = np.load(p.with_name(name + "_n.npy")).astype(np.float32)
        mask = np.asarray(Image.open(p.with_name(name + "_m.png"))) > 127
        if self.train:
            s = random.uniform(0.6, 1.0)
            w = int(img.width * s)
            x0, y0 = random.randint(0, img.width - w), random.randint(0, img.height - w)
            img = img.crop((x0, y0, x0 + w, y0 + w)).resize((self.size, self.size), Image.BILINEAR)
            n = np.stack([np.asarray(Image.fromarray(n[y0:y0 + w, x0:x0 + w, k]).resize((self.size, self.size), Image.BILINEAR)) for k in range(3)], -1)
            mask = np.asarray(Image.fromarray(mask[y0:y0 + w, x0:x0 + w].astype(np.uint8) * 255).resize((self.size, self.size), Image.NEAREST)) > 127
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                n = n[:, ::-1].copy()
                n[..., 0] *= -1
                mask = mask[:, ::-1].copy()
            if random.random() < 0.15:
                img = img.convert("L").convert("RGB")
            if random.random() < 0.2:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
            arr = np.asarray(img, np.float32) / 255.0
            arr = np.clip((arr - 0.5) * random.uniform(0.75, 1.25) + 0.5 + random.uniform(-0.08, 0.08), 0, 1)
            if random.random() < 0.5:
                g = arr.mean(-1, keepdims=True)
                arr = np.clip(g + (arr - g) * random.uniform(0.5, 1.4), 0, 1)
        else:
            if img.width != self.size:
                img = img.resize((self.size, self.size), Image.BILINEAR)
                n = np.stack([np.asarray(Image.fromarray(n[..., k]).resize((self.size, self.size), Image.BILINEAR)) for k in range(3)], -1)
                mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((self.size, self.size), Image.NEAREST)) > 127
            arr = np.asarray(img, np.float32) / 255.0
        x = torch.tensor(arr).permute(2, 0, 1)
        nt = torch.tensor(np.ascontiguousarray(n)).permute(2, 0, 1)
        nt = Fn.normalize(nt, dim=0)
        return x, nt, torch.tensor(mask), name


def angular_error(pred, gt, mask):
    cos = (pred * gt).sum(1).clamp(-1, 1)
    deg = torch.rad2deg(torch.acos(cos))
    return deg[mask]


def train(args):
    OUT.mkdir(parents=True, exist_ok=True)
    tr = ToonNormals("train", args.size, train=True)
    te = ToonNormals("test", args.size, train=False)
    print(f"train {len(tr)} samples, test {len(te)}")
    dl = torch.utils.data.DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    dlt = torch.utils.data.DataLoader(te, batch_size=args.batch, shuffle=False, num_workers=2)
    model = NormalUNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    mean, std = MEAN.to(dev), STD.to(dev)
    best, log = 1e9, []
    for ep in range(args.epochs):
        model.train()
        t0, tot, n_b = time.time(), 0.0, 0
        for x, n, m, _ in dl:
            x, n, m = x.to(dev, non_blocking=True), n.to(dev), m.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model((x - mean) / std)
            loss = ((1 - (pred.float() * n).sum(1)) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            n_b += 1
        err = evaluate(model, dlt)
        log.append({"epoch": ep + 1, "loss": round(tot / max(1, n_b), 4), "test_mean_deg": round(err["mean_deg"], 2),
                    "test_median_deg": round(err["median_deg"], 2), "seconds": round(time.time() - t0)})
        print(json.dumps(log[-1]), flush=True)
        if err["mean_deg"] < best:
            best = err["mean_deg"]
            torch.save({"state": model.state_dict(), "size": args.size, "epoch": ep + 1, "test_mean_deg": best}, OUT / "model.pt")
    (OUT / "train_log.json").write_text(json.dumps({"log": log, "best_test_mean_deg": best, "args": vars(args)}, indent=1))
    print("best test mean angular error", round(best, 2), "deg ->", OUT / "model.pt")


@torch.no_grad()
def evaluate(model, dl, by_style=None):
    model.eval()
    mean, std = MEAN.to(dev), STD.to(dev)
    errs, per = [], {}
    for x, n, m, names in dl:
        x, n, m = x.to(dev), n.to(dev), m.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model((x - mean) / std).float()
        for b in range(len(x)):
            e = angular_error(pred[b:b + 1], n[b:b + 1], m[b:b + 1])
            if len(e):
                errs.append(float(e.mean()))
                if by_style is not None:
                    per.setdefault(by_style.get(names[b], {}).get("style", "?"), []).append(float(e.mean()))
    out = {"mean_deg": float(np.mean(errs)) if errs else float("nan"), "median_deg": float(np.median(errs)) if errs else float("nan"), "n": len(errs)}
    if by_style is not None:
        out["by_style"] = {k: round(float(np.mean(v)), 2) for k, v in per.items()}
    return out


def load_model():
    ck = torch.load(OUT / "model.pt", map_location=dev)
    model = NormalUNet(pretrained=False).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck


def eval_cmd(args):
    model, ck = load_model()
    te = ToonNormals("test", ck["size"], train=False)
    dlt = torch.utils.data.DataLoader(te, batch_size=8, shuffle=False, num_workers=2)
    res = evaluate(model, dlt, by_style=te.meta)
    res["checkpoint_epoch"] = ck["epoch"]
    print(json.dumps(res, indent=1))
    (OUT / "eval_test.json").write_text(json.dumps(res, indent=1))


def apparent_pose(normals, face_mask):
    m = normals[face_mask].mean(0) if face_mask.any() else np.array([0.0, 0.0, 1.0])
    m = m / max(1e-6, np.linalg.norm(m))
    return m, math.degrees(math.atan2(m[0], max(1e-6, m[2]))), math.degrees(math.atan2(-m[1], max(1e-6, m[2])))


@torch.no_grad()
def predict_image(model, img: Image.Image, size: int):
    """RGB PIL image -> normals [H, W, 3] float32 at the image size (unit vectors, OpenGL convention)."""
    W, H = img.size
    x = torch.tensor(np.asarray(img.resize((size, size), Image.BILINEAR), np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        n = model((x - MEAN.to(dev)) / STD.to(dev)).float()
    n = Fn.interpolate(n, size=(H, W), mode="bilinear", align_corners=False)
    n = Fn.normalize(n, dim=1)[0].permute(1, 2, 0).cpu().numpy()
    return n


def predict(args):
    model, ck = load_model()
    stems = args.stems
    if args.all:
        stems = sorted(p.stem[:-5] for p in M1.glob("*_rgba.png") if "_" in p.stem and not any(t in p.stem for t in ("_face_", "_hair_", "_head_")))
    for s in stems:
        rgba = Image.open(M1 / f"{s}_rgba.png").convert("RGBA")
        img = Image.new("RGB", rgba.size, (255, 255, 255))
        img.paste(rgba, (0, 0), rgba)
        t0 = time.time()
        n = predict_image(model, img, ck["size"])
        np.save(M1 / f"{s}_normals_toon.npy", n.astype(np.float16))
        vis = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
        alpha = np.asarray(rgba)[..., 3] > 127
        vis[~alpha] = 255
        Image.fromarray(vis).save(M1 / f"{s}_normals_toon.png")
        fm = M1 / f"{s}_face_mask.png"
        face = np.asarray(Image.open(fm).convert("L")) > 127 if fm.exists() else alpha
        m, yaw, pitch = apparent_pose(n, face)
        (M1 / f"{s}_normals_toon.json").write_text(json.dumps({"stem": s, "model": "toon_normals resnet34-unet", "epoch": ck["epoch"],
                                                               "mean_face_normal": [round(float(v), 3) for v in m],
                                                               "apparent_yaw_deg": round(yaw, 1), "apparent_pitch_deg": round(pitch, 1),
                                                               "seconds": round(time.time() - t0, 2)}, indent=1))
        print(f"{s}: yaw {yaw:+.1f} pitch {pitch:+.1f} ({time.time() - t0:.2f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--size", type=int, default=512)
    sub.add_parser("eval")
    p = sub.add_parser("predict")
    p.add_argument("stems", nargs="*")
    p.add_argument("--all", action="store_true")
    args = ap.parse_args()
    {"train": train, "eval": eval_cmd, "predict": predict}[args.cmd](args)


if __name__ == "__main__":
    main()
