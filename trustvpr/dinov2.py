"""Frozen DINOv2 ViT-S/14 CLS descriptors using Meta's published checkpoint."""

from hashlib import file_digest
from pathlib import Path

import PIL

from .feature_cache import SequenceFeatureCache, inference_device

DEFAULT_CACHE = Path("data/features/dinov2")
MODEL_DIR = Path("data/weights/dinov2-small")
REPOSITORY = "facebook/dinov2-small"
REVISION = "150c8e7bb7cef2d30ec31b13a517af14840ee3f7"
SOURCE = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"
CHECKPOINT_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"
DESCRIPTION = "DINOv2 ViT-S/14 pretrained CLS + exact cosine nearest neighbor"
CONFIG = {
    "architecture": "DINOv2 ViT-S/14",
    "weights": REPOSITORY,
    "revision": REVISION,
    "feature_layer": "final layer-normalized CLS token",
    "dimension": 384,
    "attention_implementation": "sdpa",
    "preprocess": {
        "color": "RGB",
        "resize_shorter_side": 256,
        "interpolation": "bicubic",
        "center_crop_width_height": [224, 224],
        "scale_pixel_values_to": [0, 1],
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    },
}


class SequenceFeatures(SequenceFeatureCache):
    name = "DINOv2"
    config = CONFIG
    checkpoint_sha256 = CHECKPOINT_SHA256

    def load_model(self) -> None:
        import torch
        import torchvision
        import transformers
        from torchvision import transforms
        from transformers import Dinov2Model

        self.device = inference_device(torch, self.requested_device)
        for filename, expected in (("config.json", CONFIG_SHA256), ("model.safetensors", CHECKPOINT_SHA256)):
            path = MODEL_DIR / filename
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(f"{SOURCE}/{filename}", str(path), hash_prefix=expected)
            with path.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected DINOv2 file checksum: {path}")

        model, loading = Dinov2Model.from_pretrained(
            MODEL_DIR, local_files_only=True, use_safetensors=True,
            output_loading_info=True, attn_implementation=CONFIG["attention_implementation"],
        )
        if any(loading.get(field) for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"DINOv2 checkpoint did not load exactly: {loading}")

        prep = CONFIG["preprocess"]
        self.torch = torch
        self.transform = transforms.Compose([
            transforms.Resize(prep["resize_shorter_side"], interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(prep["center_crop_width_height"]),
            transforms.ToTensor(),
            transforms.Normalize(prep["normalize_mean"], prep["normalize_std"]),
        ])
        self.model = model.requires_grad_(False).eval().to(self.device)
        self.provenance = {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "config_sha256": CONFIG_SHA256,
            "weights_url": f"{SOURCE}/model.safetensors",
            "device": self.device,
            "batch_size": self.batch_size,
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "transformers": transformers.__version__,
            "pillow": PIL.__version__,
        }

    def encode_batch(self, batch):
        return self.model(pixel_values=batch, return_dict=True).last_hidden_state[:, 0, :]
