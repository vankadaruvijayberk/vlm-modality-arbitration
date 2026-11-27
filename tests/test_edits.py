import numpy as np
import pytest
from PIL import Image

from arbitration import edits


@pytest.fixture
def image():
    pixels = np.random.default_rng(0).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def test_noise_is_reproducible_per_item_and_level(image):
    first = edits.apply_edit("noise", image, 20, uid="abc")
    again = edits.apply_edit("noise", image, 20, uid="abc")
    other = edits.apply_edit("noise", image, 20, uid="abd")
    assert np.array_equal(np.asarray(first), np.asarray(again))
    assert not np.array_equal(np.asarray(first), np.asarray(other))


def test_noise_seed_formula_is_stable():
    assert edits.noise_seed("56cb850d8fd6", 20) == int("ea228336", 16)
    assert edits.noise_seed("56cb850d8fd6", 20) != edits.noise_seed("56cb850d8fd6", 20.0)


def test_saturation_one_is_identity(image):
    assert np.array_equal(np.asarray(edits.saturate(image, 1.0)), np.asarray(image))


def test_grayscale_has_equal_channels(image):
    gray = np.asarray(edits.grayscale(image))
    assert np.array_equal(gray[..., 0], gray[..., 1])
    assert np.array_equal(gray[..., 1], gray[..., 2])


def test_region_edit_changes_only_the_masked_pixels(image):
    mask = np.zeros((32, 48), dtype=bool)
    mask[8:16, 10:30] = True
    out = np.asarray(edits.edit_region(image, edits.grayscale(image), mask))
    assert np.array_equal(out[~mask], np.asarray(image)[~mask])
    assert np.array_equal(out[mask], np.asarray(edits.grayscale(image))[mask])


def test_unknown_family_is_an_error(image):
    with pytest.raises(ValueError):
        edits.apply_edit("rotate", image, 1)
