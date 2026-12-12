"""Frozen SALAD v1.0.0 descriptors with the authors' aggregation implementation."""

import sys
from hashlib import file_digest
from importlib import import_module, util
from pathlib import Path

import PIL

from .feature_cache import SequenceFeatureCache, inference_device

DEFAULT_CACHE = Path("data/features/salad")
MODEL_DIR = Path("data/weights/salad")
RELEASE = "v1.0.0"
SALAD_REVISION = "418b0d82635ae5780e888cc031592e43e607d663"
BACKBONE_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHT_URL = f"https://github.com/serizba/salad/releases/download/{RELEASE}/dino_salad.ckpt"
CHECKPOINT_SHA256 = "6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada"
AGGREGATION_SHA256 = "9bc30cdaff9b0670d263b250d2549b56d24d23b52a16521786e14de58379f76c"
BACKBONE_SHA256 = "04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48"
DESCRIPTION = "GSV-Cities pretrained SALAD v1.0.0 with DINOv2 ViT-B/14 + exact cosine nearest neighbor"
CONFIG = {
    "architecture": "DINOv2 ViT-B/14 + SALAD",
    "weights": "serizba/salad dino_salad.ckpt",
    "release": RELEASE,
    "salad_revision": SALAD_REVISION,
    "backbone_revision": BACKBONE_REVISION,
    "training_dataset": "GSV-Cities",
    "dimension": 8448,
    "aggregation": {"num_channels": 768, "num_clusters": 64, "cluster_dim": 128, "token_dim": 256, "sinkhorn_iterations": 3},
    "preprocess": {
        "color": "RGB",
        "resize_width_height": [322, 322],
        "interpolation": "bilinear",
        "scale_pixel_values_to": [0, 1],
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    },
}


def model_asset(torch, filename: str, url: str, checksum: str) -> Path:
    path = MODEL_DIR / filename
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=checksum)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unexpected SALAD asset checksum: {path}")
    return path


def backbone_from_archive(path: Path):
    source = str(path.resolve() / f"dinov2-{BACKBONE_REVISION}")
    sys.path.insert(0, source)
    try:
        module = import_module("dinov2.hub.backbones")
        if not Path(module.__file__).is_relative_to(source):
            raise ValueError("A different DINOv2 source is already loaded in this process")
        return module.dinov2_vitb14(pretrained=False)
    finally:
        sys.path.remove(source)


class SequenceFeatures(SequenceFeatureCache):
    name = "SALAD"
    config = CONFIG
    checkpoint_sha256 = CHECKPOINT_SHA256

    def load_model(self) -> None:
        import torch
        import torchvision
        from torchvision import transforms

        self.device = inference_device(torch, self.requested_device)
        checkpoint = model_asset(torch, "dino_salad.ckpt", WEIGHT_URL, CHECKPOINT_SHA256)
        source = model_asset(
            torch, "dinov2-source.zip",
            f"https://codeload.github.com/facebookresearch/dinov2/zip/{BACKBONE_REVISION}", BACKBONE_SHA256,
        )
        aggregation_file = model_asset(
            torch, "salad_aggregation.py",
            f"https://raw.githubusercontent.com/serizba/salad/{SALAD_REVISION}/models/aggregators/salad.py", AGGREGATION_SHA256,
        )
        backbone = backbone_from_archive(source)
        spec = util.spec_from_file_location("trustvpr_salad_aggregation", aggregation_file)
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = {key: CONFIG["aggregation"][key] for key in ("num_channels", "num_clusters", "cluster_dim", "token_dim")}
        aggregator = module.SALAD(**args)

        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        backbone_prefix, aggregation_prefix = "backbone.model.", "aggregator."
        if not all(key.startswith((backbone_prefix, aggregation_prefix)) for key in state):
            raise ValueError("Unexpected parameter names in the SALAD release checkpoint")
        backbone.load_state_dict({key.removeprefix(backbone_prefix): value for key, value in state.items()
                                 if key.startswith(backbone_prefix)}, strict=True)
        aggregator.load_state_dict({key.removeprefix(aggregation_prefix): value for key, value in state.items()
                                   if key.startswith(aggregation_prefix)}, strict=True)

        prep = CONFIG["preprocess"]
        self.torch = torch
        self.transform = transforms.Compose([
            transforms.Resize(prep["resize_width_height"], interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(prep["normalize_mean"], prep["normalize_std"]),
        ])
        self.model = torch.nn.ModuleDict({"backbone": backbone, "aggregator": aggregator})
        self.model.requires_grad_(False).eval().to(self.device)
        self.provenance = {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "backbone_source_sha256": BACKBONE_SHA256,
            "aggregation_source_sha256": AGGREGATION_SHA256,
            "weights_url": WEIGHT_URL,
            "device": self.device,
            "gpu": torch.cuda.get_device_name() if self.device == "cuda" else None,
            "batch_size": self.batch_size,
            "precision": "float16 autocast" if self.device == "cuda" else "float32",
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
        }

    def encode_batch(self, batch):
        backbone = self.model["backbone"]
        with self.torch.autocast(self.device, dtype=self.torch.float16, enabled=self.device == "cuda"):
            features = backbone.forward_features(batch)
            height, width = (axis // 14 for axis in batch.shape[-2:])
            patches = features["x_norm_patchtokens"].transpose(1, 2).reshape(batch.shape[0], 768, height, width)
            return self.model["aggregator"]((patches, features["x_norm_clstoken"]))
