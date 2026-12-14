"""Anime face part segmentation (7 classes): vendored UNet from siyeong0/Anime-Face-Segmentation (MIT).

Architecture copied from https://github.com/siyeong0/Anime-Face-Segmentation/blob/main/network.py (MobileNetV2
  encoder + light decoder, 3x512x512 -> 7x512x512 softmax). Weights: ``UNet.pth`` hosted at
  ``bdsqlsz/qinglong_controlnet-lllite`` (Annotators/), the copy used by comfyui_controlnet_aux.
"""
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torchvision
from huggingface_hub import hf_hub_download
from PIL import Image

CLASSES = ["background", "hair", "eye", "mouth", "face", "skin", "clothes"]
PALETTE = [(255, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 255), (0, 255, 0), (0, 255, 255), (255, 0, 255)]
INPUT_SIZE = 512


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        mob = torchvision.models.mobilenet_v2(weights=None).features
        self.en_block0 = nn.Sequential(mob[0], mob[1])
        self.en_block1 = nn.Sequential(mob[2], mob[3])
        self.en_block2 = nn.Sequential(mob[4], mob[5], mob[6])
        self.en_block3 = nn.Sequential(*[mob[i] for i in range(7, 14)])
        self.en_block4 = nn.Sequential(mob[14], mob[15], mob[16])

        def de(cin, cout):
            return nn.Sequential(nn.UpsamplingNearest2d(scale_factor=2), nn.Conv2d(cin, cout, 3, padding=1),
                                 nn.InstanceNorm2d(cout), nn.LeakyReLU(0.1), nn.Dropout(p=0.2))

        self.de_block4 = de(160, 96)
        self.de_block3 = de(96 * 2, 32)
        self.de_block2 = de(32 * 2, 24)
        self.de_block1 = de(24 * 2, 16)
        self.de_block0 = nn.Sequential(nn.UpsamplingNearest2d(scale_factor=2),
                                       nn.Conv2d(16 * 2, len(CLASSES), 3, padding=1), nn.Softmax2d())

    def forward(self, x):
        e0 = self.en_block0(x)
        e1 = self.en_block1(e0)
        e2 = self.en_block2(e1)
        e3 = self.en_block3(e2)
        e4 = self.en_block4(e3)
        d4 = self.de_block4(e4)
        d3 = self.de_block3(torch.cat((d4, e3), 1))
        d2 = self.de_block2(torch.cat((d3, e2), 1))
        d1 = self.de_block1(torch.cat((d2, e1), 1))
        return self.de_block0(torch.cat((d1, e0), 1))


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def load_model(device=None):
    device = device or default_device()
    path = hf_hub_download("bdsqlsz/qinglong_controlnet-lllite", "Annotators/UNet.pth")
    model = UNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)


@torch.no_grad()
def segment_probs(img: Image.Image, device=None) -> np.ndarray:
    """Class probabilities (7, H, W) at the image's own resolution. `img` is RGB; square input expected (M0
    output), non-square images are resized anisotropically to 512x512.
    """
    device = device or default_device()
    model = load_model(device)
    x = np.asarray(img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
    y = model(x)
    y = torch.nn.functional.interpolate(y, size=(img.height, img.width), mode="bilinear", align_corners=False)
    return y[0].cpu().numpy()


def labels_to_image(labels: np.ndarray) -> Image.Image:
    """Colour the (H, W) argmax label map with the reference palette."""
    pal = np.array(PALETTE, dtype=np.uint8)
    return Image.fromarray(pal[labels])
