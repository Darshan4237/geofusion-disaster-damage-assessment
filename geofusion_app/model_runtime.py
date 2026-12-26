"""Adaptive Swin-Tiny inference matching the project's Colab notebook."""

from __future__ import annotations

import io
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import swin_t
from torchvision import transforms


CLASS_NAMES = ["Minor Damage", "Moderate Damage", "Severe Damage"]
APP_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = Path(os.environ.get("GEOFUSION_CHECKPOINT_DIR", "instance/checkpoints"))
if not CHECKPOINT_DIR.is_absolute():
    CHECKPOINT_DIR = APP_DIR / CHECKPOINT_DIR
STREET_CHECKPOINT = "street_swin_tiny_clahe.pth"
SATELLITE_CHECKPOINT = "satellite_swin_tiny_clahe.pth"
ADAPTIVE_CHECKPOINT = "swin_tiny_adaptive_reliability.pth"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class SwinFeatureEncoder(nn.Module):
    """Expose the notebook's [batch, 768, 7, 7] Swin feature maps."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.features = model.features
        self.norm = model.norm

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        features = self.norm(features)
        return features.permute(0, 3, 1, 2).contiguous()


class SwinAdaptiveReliabilityFusion(nn.Module):
    """Architecture copied from the adaptive Swin-Tiny notebook step."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.street_projection = nn.Linear(768, embed_dim)
        self.satellite_projection = nn.Linear(768, embed_dim)
        self.street_to_satellite = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )
        self.satellite_to_street = nn.MultiheadAttention(
            embed_dim, num_heads, batch_first=True
        )
        self.street_norm = nn.LayerNorm(embed_dim)
        self.satellite_norm = nn.LayerNorm(embed_dim)
        self.reliability_network = nn.Sequential(
            nn.Linear(embed_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3),
        )

    def forward(self, street_features: torch.Tensor, satellite_features: torch.Tensor):
        street_tokens = street_features.flatten(2).transpose(1, 2)
        satellite_tokens = satellite_features.flatten(2).transpose(1, 2)
        street_tokens = self.street_projection(street_tokens)
        satellite_tokens = self.satellite_projection(satellite_tokens)

        street_attended, _ = self.street_to_satellite(
            street_tokens, satellite_tokens, satellite_tokens, need_weights=False
        )
        satellite_attended, _ = self.satellite_to_street(
            satellite_tokens, street_tokens, street_tokens, need_weights=False
        )
        street_global = self.street_norm(street_tokens + street_attended).mean(dim=1)
        satellite_global = self.satellite_norm(
            satellite_tokens + satellite_attended
        ).mean(dim=1)

        joined = torch.cat([street_global, satellite_global], dim=1)
        weights = F.softmax(self.reliability_network(joined), dim=1)
        fused = weights[:, 0:1] * street_global + weights[:, 1:2] * satellite_global
        return self.classifier(fused), weights


class AdaptiveSwinInference(nn.Module):
    def __init__(self, street_encoder: nn.Module, satellite_encoder: nn.Module):
        super().__init__()
        self.street_encoder = street_encoder
        self.satellite_encoder = satellite_encoder
        self.adaptive_fusion = SwinAdaptiveReliabilityFusion()

    def forward(self, street: torch.Tensor, satellite: torch.Tensor):
        return self.adaptive_fusion(
            self.street_encoder(street), self.satellite_encoder(satellite)
        )


class ModelUnavailable(RuntimeError):
    """Raised when the trained model checkpoint files have not been installed."""


_model: AdaptiveSwinInference | None = None
_device: torch.device | None = None
_model_lock = Lock()


def checkpoint_status() -> dict:
    paths = {
        "street": CHECKPOINT_DIR / STREET_CHECKPOINT,
        "satellite": CHECKPOINT_DIR / SATELLITE_CHECKPOINT,
        "adaptive": CHECKPOINT_DIR / ADAPTIVE_CHECKPOINT,
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    return {
        "ready": not missing,
        "missing": missing,
        "directory": str(CHECKPOINT_DIR.resolve()),
    }


def enhance_image(image_bytes: bytes) -> tuple[Image.Image, bytes]:
    """Apply the notebook's LAB-L CLAHE settings and return RGB image + PNG."""
    try:
        original = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc

    rgb = np.asarray(original)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(
        cv2.merge([clahe.apply(lightness), channel_a, channel_b]),
        cv2.COLOR_LAB2RGB,
    )
    enhanced_image = Image.fromarray(enhanced)
    output = io.BytesIO()
    enhanced_image.save(output, format="PNG", optimize=True)
    return enhanced_image, output.getvalue()


def image_tensor(enhanced_image: Image.Image) -> torch.Tensor:
    return IMAGE_TRANSFORM(enhanced_image).unsqueeze(0)


def gradcam_overlay(image: Image.Image, feature_map: torch.Tensor, gradient: torch.Tensor) -> bytes:
    """Render a Grad-CAM overlay from the final spatial feature map."""
    activations = feature_map.detach()[0]
    gradients = gradient.detach()[0]
    channel_weights = gradients.mean(dim=(1, 2))
    cam = torch.relu((channel_weights[:, None, None] * activations).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / cam.max().clamp_min(1e-8)
    cam_array = (cam.cpu().numpy() * 255).astype(np.uint8)
    cam_array = cv2.resize(cam_array, image.size, interpolation=cv2.INTER_CUBIC)
    heatmap = cv2.applyColorMap(cam_array, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    source = np.asarray(image.convert("RGB"))
    overlay = cv2.addWeighted(source, 0.58, heatmap, 0.42, 0)
    output = io.BytesIO()
    Image.fromarray(overlay).save(output, format="PNG", optimize=True)
    return output.getvalue()


def _load_checkpoint(path: Path, device: torch.device) -> dict:
    # The project's files are PyTorch state dictionaries created by torch.save.
    value = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(value, dict):
        raise RuntimeError(f"Unexpected checkpoint format: {path.name}")
    return value


def load_model() -> tuple[AdaptiveSwinInference, torch.device]:
    global _model, _device
    with _model_lock:
        if _model is not None and _device is not None:
            return _model, _device

        status = checkpoint_status()
        if not status["ready"]:
            expected = ", ".join(status["missing"])
            raise ModelUnavailable(
                "Trained Swin-Tiny checkpoints are missing: " + expected
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        street_base = swin_t(weights=None)
        satellite_base = swin_t(weights=None)
        for base, filename in (
            (street_base, STREET_CHECKPOINT),
            (satellite_base, SATELLITE_CHECKPOINT),
        ):
            base.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(base.head.in_features, 3),
            )
            base.load_state_dict(_load_checkpoint(CHECKPOINT_DIR / filename, device))

        model = AdaptiveSwinInference(
            SwinFeatureEncoder(street_base),
            SwinFeatureEncoder(satellite_base),
        )
        adaptive_state = _load_checkpoint(
            CHECKPOINT_DIR / ADAPTIVE_CHECKPOINT, device
        )
        prefix = "adaptive_fusion."
        fusion_state = {
            key[len(prefix):]: value
            for key, value in adaptive_state.items()
            if key.startswith(prefix)
        }
        if not fusion_state:
            raise RuntimeError(
                "The adaptive checkpoint does not contain adaptive_fusion weights. "
                "Use swin_tiny_adaptive_reliability.pth from the notebook."
            )
        model.adaptive_fusion.load_state_dict(fusion_state, strict=True)
        model.to(device).eval()
        _model, _device = model, device
        return _model, _device


def predict(street_image: Image.Image, satellite_image: Image.Image) -> dict:
    model, device = load_model()
    with torch.enable_grad():
        street = image_tensor(street_image).to(device)
        satellite = image_tensor(satellite_image).to(device)
        street_features = model.street_encoder(street)
        satellite_features = model.satellite_encoder(satellite)
        logits, reliability = model.adaptive_fusion(street_features, satellite_features)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
        weights = reliability[0].cpu().tolist()
    predicted_id = int(np.argmax(probabilities))
    street_gradient, satellite_gradient = torch.autograd.grad(
        logits[0, predicted_id], (street_features, satellite_features)
    )
    return {
        "predicted_class_id": predicted_id,
        "predicted_class": CLASS_NAMES[predicted_id],
        "confidence": float(probabilities[predicted_id]),
        "probabilities": probabilities,
        "weights": {"street": float(weights[0]), "satellite": float(weights[1])},
        "device": str(device),
        "street_gradcam_png": gradcam_overlay(street_image, street_features, street_gradient),
        "satellite_gradcam_png": gradcam_overlay(satellite_image, satellite_features, satellite_gradient),
    }
