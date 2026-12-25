"""Common display conventions for the offline MRI viewers."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def central_slices(
    volume: np.ndarray, spacing: tuple[float, ...]
) -> Iterator[tuple[np.ndarray, float, float]]:
    """Yield grayscale pixels and the physical width and height relative to the longest axis."""
    i, j, k = (size // 2 for size in volume.shape)
    planes = (volume[i, ::-1, :], volume[::-1, j, :], volume[:, ::-1, k].T)
    low, high = np.percentile(np.concatenate([p.ravel() for p in planes]), [0.1, 99.9])
    if high <= low:
        low, high = float(volume.min()), float(volume.max())
    extent = np.multiply(volume.shape, spacing, dtype=float)
    extent /= extent.max()
    # Column and row axes match the interactive VS Code viewer.
    for plane, (x, y) in zip(planes, ((2, 1), (2, 0), (0, 1)), strict=True):
        values = (plane.astype(float) - low) * 255 / (high - low)
        yield np.clip(values, 0, 255).astype(np.uint8), float(extent[x]), float(extent[y])


def render_viewer(template: str, data: dict | list, output: Path) -> None:
    """Embed JSON as data. Escape markup even when filenames contain HTML."""
    source = Path(__file__).with_name(template).read_text(encoding="utf-8")
    if source.count("<!--VIEWER_DATA-->") != 1:
        raise ValueError(f"Missing or duplicate data placeholder in {template}")
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(source.replace("<!--VIEWER_DATA-->", encoded), encoding="utf-8")
