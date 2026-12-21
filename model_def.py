"""Shared model definition, transforms, and Grad-CAM utility for Car vs Truck classification."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# Standard ImageNet normalization used by pretrained torchvision backbones
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_CLASSES = ["Car", "Truck"]
DEFAULT_IMG_SIZE = 128
DEFAULT_ARCH = "mobilenet_v2"


def get_inference_transform(img_size: int = DEFAULT_IMG_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_flip_transform(img_size: int = DEFAULT_IMG_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_backbone(arch: str = DEFAULT_ARCH, pretrained: bool = False) -> Tuple[nn.Module, int]:
    """Return convolutional feature extractor and its output embedding dimension."""
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        return net.features, net.last_channel
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        return net.features, net.classifier[0].in_features
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_large(weights=weights)
        return net.features, net.classifier[0].in_features
    raise ValueError(f"Unsupported architecture: {arch}")


class CarTruckClassifier(nn.Module):
    """Self-contained backbone + linear classification head."""

    def __init__(
        self,
        arch: str = DEFAULT_ARCH,
        num_classes: int = 2,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.features, feat_dim = build_backbone(arch=arch, pretrained=pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feat_dim, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        pooled = self.pool(fmap)
        return torch.flatten(pooled, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


def save_checkpoint(
    path: Path,
    model: CarTruckClassifier,
    classes: list[str],
    img_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "arch": model.arch,
            "classes": classes,
            "img_size": img_size,
            "norm_mean": IMAGENET_MEAN,
            "norm_std": IMAGENET_STD,
        },
        path,
    )


def load_checkpoint(
    path: Path, device: str = "cpu"
) -> Tuple[CarTruckClassifier, dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    model = CarTruckClassifier(
        arch=ckpt["arch"],
        num_classes=len(ckpt["classes"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    meta = {
        "arch": ckpt["arch"],
        "classes": list(ckpt["classes"]),
        "img_size": int(ckpt["img_size"]),
        "norm_mean": ckpt.get("norm_mean", IMAGENET_MEAN),
        "norm_std": ckpt.get("norm_std", IMAGENET_STD),
    }
    return model, meta


def compute_gradcam(
    model: CarTruckClassifier,
    pil_image: Image.Image,
    target_class: int,
    img_size: int = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for the target class."""
    model.eval()
    transform = get_inference_transform(img_size)
    rgb = pil_image.convert("RGB")
    x = transform(rgb).unsqueeze(0)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.features[-1]

    def fwd_hook(_module, _inp, out):
        activations.append(out)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, target_class]
        score.backward()

        act = activations[0].detach()[0]  # (C, H, W)
        grad = gradients[0].detach()[0]   # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * act).sum(dim=0)
        cam = F.relu(cam)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        cam_np = cam.numpy()
        cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(
            rgb.size, resample=Image.BILINEAR
        )
        return np.asarray(cam_img, dtype=np.float32) / 255.0
    finally:
        h_fwd.remove()
        h_bwd.remove()
