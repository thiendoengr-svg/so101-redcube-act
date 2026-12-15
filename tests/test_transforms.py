"""Image augmentations used for training: photometric only, never move pixels."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from so101_redcube.transforms import REAL_CAM_TFS, JpegFloat, make_image_transforms  # noqa: E402


def _dot_image():
    img = torch.zeros(3, 128, 224)
    img[:, 40, 150] = 1.0  # one white pixel
    return img


def test_transforms_keep_geometry():
    tf = make_image_transforms()
    for seed in range(20):
        torch.manual_seed(seed)
        out = tf(_dot_image())
        assert out.shape == (3, 128, 224)
        flat = int(out.sum(0).argmax())
        assert divmod(flat, 224) == (40, 150)


def test_jpeg_float_roundtrip():
    img = torch.rand(3, 128, 128)
    out = JpegFloat(quality=(40, 90))(img)
    assert out.shape == img.shape and out.dtype == img.dtype
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


def test_no_affine_in_config():
    types = {cfg.type for cfg in REAL_CAM_TFS.values()}
    assert "RandomAffine" not in types and "SharpnessJitter" not in types
