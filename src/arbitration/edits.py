"""Image edits used as interventions in both papers."""

import hashlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def blur(image, radius):
    return image.filter(ImageFilter.GaussianBlur(radius))


def noise_seed(uid, level):
    """Seed tied to the item and the level, so a rerun adds the same noise.

    The level enters as it is written: the runs passed integer levels, and 20 and 20.0
    give different seeds.
    """
    return int(hashlib.md5(f"{uid}:{level}".encode()).hexdigest()[:8], 16)


def add_noise(image, sigma, seed=0):
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    noise = np.random.default_rng(seed).normal(0, sigma, pixels.shape)
    return Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))


def grayscale(image):
    return ImageOps.grayscale(image).convert("RGB")


def saturate(image, factor):
    """factor 0 removes color, 1 leaves the image unchanged, above 1 raises saturation."""
    return ImageEnhance.Color(image.convert("RGB")).enhance(factor)


def apply_edit(family, image, level, uid=""):
    if family == "blur":
        return blur(image, level)
    if family == "noise":
        return add_noise(image, level, noise_seed(uid, level))
    if family == "saturation":
        return saturate(image, level)
    raise ValueError(f"unknown edit family {family!r}")


def edit_region(image, edited, mask):
    """Take pixels from `edited` where the mask is set and from `image` elsewhere.

    `mask` is a boolean array of shape (height, width). Editing the object uses the
    object mask, editing the rest uses its complement, and restoring a region of a
    degraded image swaps the roles of the two images.
    """
    base = np.asarray(image.convert("RGB"))
    other = np.asarray(edited.convert("RGB"))
    return Image.fromarray(np.where(np.asarray(mask, dtype=bool)[..., None], other, base))
