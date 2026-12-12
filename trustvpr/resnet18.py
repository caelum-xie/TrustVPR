"""Frozen Torchvision ResNet18 descriptors and validated per-sequence caches."""

from hashlib import file_digest
from pathlib import Path

import PIL

from .feature_cache import SequenceFeatureCache, inference_device

DEFAULT_CACHE = Path("data/features/resnet18")
CHECKPOINT = Path("data/weights/resnet18-f37072fd.pth")
CHECKPOINT_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
DESCRIPTION = "ImageNet-1K pretrained ResNet18 avgpool + exact cosine nearest neighbor"
CONFIG = {
    "architecture": "ResNet18",
    "weights": "IMAGENET1K_V1",
    "feature_layer": "avgpool before the classifier",
    "dimension": 512,
    "preprocess": {
        "color": "RGB",
        "resize_shorter_side": 256,
        "interpolation": "bilinear",
        "center_crop_width_height": [224, 224],
        "scale_pixel_values_to": [0, 1],
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    },
}


def checkpoint_digest() -> str:
    with CHECKPOINT.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected ResNet18 checkpoint SHA-256 {digest} in {CHECKPOINT}")
    return digest


class SequenceFeatures(SequenceFeatureCache):
    name = "ResNet18"
    config = CONFIG
    checkpoint_sha256 = CHECKPOINT_SHA256

    def load_model(self) -> None:
        import torch
        import torchvision
        from torchvision.models import ResNet18_Weights, resnet18

        device = inference_device(torch, self.requested_device)

        weights = ResNet18_Weights.IMAGENET1K_V1
        if not CHECKPOINT.is_file():
            CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(weights.url, str(CHECKPOINT), hash_prefix=CHECKPOINT_SHA256)
        digest = checkpoint_digest()
        model = resnet18(weights=None)
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()

        self.torch = torch
        self.device = device
        self.transform = weights.transforms()
        self.model = model.requires_grad_(False).eval().to(device)
        self.provenance = {
            "checkpoint_sha256": digest,
            "weights_url": weights.url,
            "device": device,
            "batch_size": self.batch_size,
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
        }
