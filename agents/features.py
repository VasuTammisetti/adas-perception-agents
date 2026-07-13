"""Frozen embedding extractor for drift monitoring.

A fixed, pretrained ResNet-18 backbone (ImageNet weights, never updated)
maps each frame to a 512-d embedding. Because the extractor is frozen,
any movement in embedding statistics reflects a change in the INPUT
distribution - not a change in the monitor itself. This is the standard
trick for input-drift detection on unstructured data.
"""
import numpy as np
import torch
import torchvision


class FrameEmbedder:
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        backbone = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        # everything up to global average pool -> 512-d
        self.model = torch.nn.Sequential(
            *list(backbone.children())[:-1]).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406],
                                 device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225],
                                device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 RGB -> (512,) float32 embedding."""
        x = torch.from_numpy(image_rgb).to(self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        x = torch.nn.functional.interpolate(
            x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.model(x).squeeze().cpu().numpy().astype(np.float32)
