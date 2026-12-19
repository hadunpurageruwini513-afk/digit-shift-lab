"""Deterministic, label-free 8x8 stress tests. No access to datasets or models."""
from math import cos, radians, sin

import torch
import torch.nn.functional as F

from dataset import translate

DIRECTIONS = (("left", 0, -1), ("right", 0, 1), ("up", -1, 0), ("down", 1, 0))
SEED = 20261215


def _rotate(x, angle):
    # grid_sample takes output-to-source coordinates. The screen y axis points down.
    # Positive angles rotate the displayed image counterclockwise.
    theta = radians(angle)
    c, s = cos(theta), sin(theta)
    transform = x.new_tensor([[c, -s, 0], [s, c, 0]]).expand(len(x), -1, -1)
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=False).clamp_(0, 1)


def perturbations(x, *, ids=None):
    """Yield (family, level, images), excluding clean, in a fixed order.

    Pass a whole split in a fixed order, or supply original row indices (0..9999)
    on every call for chunked/shuffled evaluation. Keep the same convention
    for all models and all paired seeds. The random draws never use global RNG.
    """
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.float32:
        raise TypeError("x must be a CPU float32 tensor")
    if x.ndim != 4 or tuple(x.shape[1:]) != (1, 8, 8) or not 1 <= len(x) <= 10000:
        raise ValueError("expected 1..10000 images with shape (1, 8, 8)")
    if not bool(torch.isfinite(x).all()) or x.min() < 0 or x.max() > 1:
        raise ValueError("pixel values must be finite and in [0,1]")
    if ids is None:
        ids = torch.arange(len(x), device="cpu")
    else:
        ids = torch.as_tensor(ids)
        if (ids.device.type != "cpu" or ids.shape != (len(x),)
                or ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                or ids.min() < 0 or int(ids.max()) >= 10000):
            raise ValueError("each image needs a CPU integer index from 0 to 9999")
        ids = ids.long()
        if len(torch.unique(ids)) != len(ids):
            raise ValueError("ids must be unique within a batch")
    count = 10000  # fixed shape across chunk sizes, permutations and domains

    def field(stream, shape, *, gaussian=False):
        rng = torch.Generator(device="cpu").manual_seed(SEED + stream)
        sampler = torch.randn if gaussian else torch.rand
        return sampler((count, *shape), generator=rng, device="cpu",
                       dtype=torch.float32).index_select(0, ids)

    for family, dy, dx in DIRECTIONS:
        for distance in (1, 2):
            yield family, distance, translate(x, dy=dy * distance, dx=dx * distance)
    for angle in (-10, 10, -20, 20):
        yield "rotate", angle, _rotate(x, angle)

    noise = field(0, (1, 8, 8), gaussian=True)
    for sigma in (0.05, 0.10):
        yield "gaussian", sigma, (x + sigma * noise).clamp(0, 1)
    select = field(1, (1, 8, 8))
    values = (field(2, (1, 8, 8)) < 0.5).float()
    for probability in (0.03, 0.08):
        yield "salt_pepper", probability, torch.where(select < probability, values, x)

    # Identical uniform draws give nested squares, including all valid edge starts.
    uv = field(3, (2,))
    row, col = torch.arange(8, device="cpu").view(1, 8, 1), torch.arange(8, device="cpu").view(1, 1, 8)
    for side in (1, 2):
        y, z = (uv * (9 - side)).long().clamp(0, 8-side).unbind(1)
        dy, dx = row - y[:, None, None], col - z[:, None, None]
        mask = (dy >= 0) & (dy < side) & (dx >= 0) & (dx < side)
        yield "occlusion", side, x.masked_fill(mask[:, None], 0)

    for offset in (-0.1, 0.1, -0.2, 0.2):
        yield "brightness", offset, (x + offset).clamp(0, 1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    for factor in (0.8, 1.2, 0.6, 1.4):
        yield "contrast", factor, (mean + factor * (x - mean)).clamp(0, 1)
