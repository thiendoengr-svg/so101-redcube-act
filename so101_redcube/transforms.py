"""Training-time image augmentations that make clean sim renders look more like a real USB camera.

Each frame gets up to 3 of: brightness / contrast / saturation x0.8-1.2, hue +-0.02, Gaussian noise sigma <= 0.03,
blur sigma 0.1-1.0, JPEG quality 40-90.

No shifts or rotations (LeRobot's default set has RandomAffine): the table camera is calibrated and the policy
reads the cube position from pixel coordinates, so moving pixels would teach wrong positions. Hue is kept small
(LeRobot default +-0.05) so the red cube stays red.

`install()` swaps these into LeRobot's ImageTransforms; call it before `lerobot_train.main()`.
"""
from __future__ import annotations

import torch
from torchvision.transforms import v2

import lerobot.datasets.transforms as lt
from lerobot.datasets.transforms import ImageTransformConfig, ImageTransforms, ImageTransformsConfig


class JpegFloat(v2.Transform):
    """JPEG compression for float images in [0, 1] (torchvision's JPEG only accepts uint8)."""

    def __init__(self, quality):
        super().__init__()
        self.jpeg = v2.JPEG(quality)

    def forward(self, img):
        if img.dtype == torch.uint8:
            return self.jpeg(img)
        out = self.jpeg((img.clamp(0, 1) * 255).round().to(torch.uint8))
        return out.to(img.dtype) / 255.0


class NoiseFloat(v2.Transform):
    """Additive Gaussian noise; sigma drawn uniformly from `sigma` on every call."""

    def __init__(self, sigma):
        super().__init__()
        self.sigma = sigma

    def forward(self, img):
        s = float(torch.empty(1).uniform_(*self.sigma))
        return (img + torch.randn_like(img) * s).clamp(0, 1)


REAL_CAM_TFS = {
    "brightness": ImageTransformConfig(type="ColorJitter", kwargs={"brightness": (0.8, 1.2)}),
    "contrast": ImageTransformConfig(type="ColorJitter", kwargs={"contrast": (0.8, 1.2)}),
    "saturation": ImageTransformConfig(type="ColorJitter", kwargs={"saturation": (0.8, 1.2)}),
    "hue": ImageTransformConfig(type="ColorJitter", kwargs={"hue": (-0.02, 0.02)}),
    "noise": ImageTransformConfig(type="Noise", kwargs={"sigma": (0.0, 0.03)}),
    "blur": ImageTransformConfig(type="GaussianBlur", kwargs={"kernel_size": 5, "sigma": (0.1, 1.0)}),
    "jpeg": ImageTransformConfig(type="Jpeg", kwargs={"quality": (40, 90)}),
}
MAX_PER_FRAME = 3

_lerobot_make = lt.make_transform_from_config
_lerobot_init = ImageTransforms.__init__


def make_transform_from_config(cfg: ImageTransformConfig):
    if cfg.type == "Noise":
        return NoiseFloat(**cfg.kwargs)
    if cfg.type == "GaussianBlur":
        return v2.GaussianBlur(**cfg.kwargs)
    if cfg.type == "Jpeg":
        return JpegFloat(**cfg.kwargs)
    return _lerobot_make(cfg)


def _init_real_cam(self, cfg: ImageTransformsConfig):
    cfg.tfs = dict(REAL_CAM_TFS)
    cfg.max_num_transforms = MAX_PER_FRAME
    _lerobot_init(self, cfg)


def install() -> None:
    """Make every LeRobot ImageTransforms use REAL_CAM_TFS (training must also pass image_transforms.enable=true)."""
    lt.make_transform_from_config = make_transform_from_config
    ImageTransforms.__init__ = _init_real_cam


def make_image_transforms() -> ImageTransforms:
    """The augmentation pipeline exactly as training sees it (for tests and previews)."""
    install()
    return ImageTransforms(ImageTransformsConfig(enable=True))
