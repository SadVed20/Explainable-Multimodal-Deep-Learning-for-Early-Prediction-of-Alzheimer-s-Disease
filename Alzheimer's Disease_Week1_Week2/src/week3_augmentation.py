"""Augment a normalized training volume without writing another copy to disk."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import affine_transform
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Augmentation:
    degrees: float = 5.0
    translation: float = 3.0
    scale_delta: float = 0.05
    noise_sd: float = 0.02
    gain_delta: float = 0.05
    seed: int = 42

    def __post_init__(self) -> None:
        limits = {
            "degrees": 5,
            "translation": 3,
            "scale_delta": 0.05,
            "noise_sd": 0.05,
            "gain_delta": 0.1,
        }
        for field, limit in limits.items():
            if not 0 <= getattr(self, field) <= limit:
                raise ValueError(f"{field} must be between 0 and {limit}.")


DEFAULT_AUGMENTATION = Augmentation()


def augment_training(
    volume: np.ndarray,
    record: Mapping,
    *,
    epoch: int = 0,
    draw: int = 0,
    config: Augmentation = DEFAULT_AUGMENTATION,
) -> tuple[np.ndarray, dict]:
    """Sample by session, epoch and draw so loader order cannot change the result."""
    if record.get("split") != "train":
        raise ValueError("Augmentation is restricted to the train partition.")
    if not record.get("patient_id") or not record.get("mri_id"):
        raise ValueError("Training augmentation needs patient_id and mri_id.")
    data = np.asarray(volume, dtype=np.float32)
    if data.ndim != 3 or not np.isfinite(data).all() or not data.any():
        raise ValueError("Expected a finite, nonempty normalized 3D MRI.")

    key = f"{config.seed}|{record['patient_id']}|{record['mri_id']}|{epoch}|{draw}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    angle = rng.uniform(-config.degrees, config.degrees)
    rotation = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.deg2rad(angle))
    scale = 1 + rng.uniform(-config.scale_delta, config.scale_delta)
    shift = rng.uniform(-config.translation, config.translation, 3)
    # SciPy maps output coordinates back to the input grid.
    matrix = rotation.as_matrix().T / scale
    center = (np.array(data.shape) - 1) / 2
    offset = center - matrix @ (center + shift)

    result = affine_transform(data, matrix, offset, order=1)
    mask = affine_transform(data != 0, matrix, offset, order=0)
    result[~mask] = 0
    result[mask] *= 1 + rng.uniform(-config.gain_delta, config.gain_delta)
    result[mask] += rng.normal(0, config.noise_sd, int(mask.sum()))
    if not result.any() or not np.isfinite(result).all():
        raise ValueError("Invalid augmented training sample.")
    return result, {**record, "augmented": True, "epoch": epoch, "draw": draw}
