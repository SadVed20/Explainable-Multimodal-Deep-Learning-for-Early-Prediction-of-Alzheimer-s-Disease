"""Validate spatial metadata and produce centered, isotropic RAS+ NIfTI volumes."""

import hashlib
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
from scipy import ndimage

from .mri import pair_files, read_bytes, voxel_digest

DEFAULT_SHAPE = (96, 96, 96)
CLIP = (0.5, 99.5)
RECIPE = "ras-isotropic-v1"
CACHE_FIELDS = ("recipe", "header_sha256", "voxel_sha256", "final_shape", "final_spacing_mm")
UNIT_MM = {"mm": 1, "meter": 1000, "micron": 0.001}
IMAGE_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    OverflowError,
    zlib.error,
    nib.filebasedimages.ImageFileError,
    nib.spatialimages.HeaderDataError,
)


def vector(values) -> str:
    return "x".join(f"{v:.8g}" for v in values)


def check_affine(affine: np.ndarray, zooms) -> str:
    if affine is None or not np.isfinite(affine).all():
        raise ValueError("Missing or nonfinite spatial affine.")
    sizes = nib.affines.voxel_sizes(affine)
    if (sizes <= 0).any() or not np.allclose(sizes, zooms, rtol=1e-4):
        raise ValueError("Affine disagrees with voxel spacing.")
    directions = affine[:3, :3] / sizes
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
        raise ValueError("Singular or sheared spatial affine.")
    codes = nib.aff2axcodes(affine)
    if None in codes:
        raise ValueError("Ambiguous spatial axes.")
    return "".join(codes)


def spatial_metadata(header, row: dict) -> np.ndarray:
    """Return the coded transform in mm. A fallback affine has no known laterality."""
    row["orientation_status"] = "FLAGGED"
    if not isinstance(header, (nib.Nifti1Header, nib.Nifti2Header)):
        raise ValueError("Ambiguous Analyze orientation without a coded NIfTI transform.")
    zooms = np.asarray(header.get_zooms()[:3], float)
    if not np.isfinite(zooms).all() or (zooms <= 0).any():
        raise ValueError("Invalid voxel spacing.")
    qcode, scode = int(header["qform_code"]), int(header["sform_code"])
    row.update(qform_code=qcode, sform_code=scode)
    if qcode == scode == 0:
        raise ValueError("Unknown orientation. Both qform and sform are uncoded.")
    if qcode not in range(6) or scode not in range(6):
        raise ValueError("Invalid spatial transform code.")
    if qcode and header["pixdim"][0] not in (-1, 1):
        raise ValueError("Invalid qform handedness.")
    qform, _ = header.get_qform(coded=True)
    sform, _ = header.get_sform(coded=True)
    if qcode and scode and not np.allclose(qform, sform, rtol=1e-5, atol=1e-3):
        raise ValueError("Ambiguous orientation. Conflicting qform and sform.")
    affine = sform if scode else qform
    row["original_orientation"] = check_affine(affine, zooms)
    unit = header.get_xyzt_units()[0]
    if unit not in UNIT_MM:
        raise ValueError("Unknown physical spacing units.")
    affine = affine.copy()
    affine[:3] *= UNIT_MM[unit]
    row.update(original_spacing_mm=vector(zooms * UNIT_MM[unit]), orientation_status="PASS")
    return affine


def load_source(path: Path, row: dict) -> nib.Nifti1Image:
    """Read one scan and record its source geometry and Week 01 voxel hash."""
    if path.name.lower().endswith((".img", ".hdr", ".img.gz", ".hdr.gz")):
        path, _ = pair_files(path)
    img = nib.load(path)
    # Read uncorrected fields too. A loader can silently repair invalid pixdims or codes.
    with read_bytes(path) as stream:
        header = type(img.header).from_fileobj(stream, check=False)
    row["header_sha256"] = hashlib.sha256(header.binaryblock).hexdigest()
    shape = header.get_data_shape()
    row["original_shape"] = vector(shape)
    if len(shape) < 3 or min(shape[:3]) < 2 or any(d != 1 for d in shape[3:]):
        raise ValueError("Expected one 3D volume, optionally with trailing singleton axes.")
    if img.get_data_dtype().kind not in "iuf" or np.prod(shape, dtype=object) > 128 * 1024**2:
        raise ValueError("Unsupported voxel type or excessive volume size.")
    raw = img.dataobj.get_unscaled().reshape(shape[:3])
    row["voxel_sha256"] = voxel_digest(raw)
    affine = spatial_metadata(header, row)
    values = raw.astype(np.float32)
    values *= img.dataobj.slope
    values += img.dataobj.inter
    if not np.isfinite(values).all() or values.min() == values.max():
        raise ValueError("Nonfinite, empty or constant source volume.")
    return nib.as_closest_canonical(nib.Nifti1Image(values, affine))


def target_grid(
    img: nib.Nifti1Image, shape=DEFAULT_SHAPE, spacing_mm: float | None = None
) -> np.ndarray:
    """Keep the physical center fixed when changing voxel size."""
    sizes = nib.affines.voxel_sizes(img.affine)
    step = spacing_mm if spacing_mm is not None else max(sizes * img.shape / shape)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Target spacing must be positive and finite.")
    linear = img.affine[:3, :3] / sizes * step
    center = nib.affines.apply_affine(img.affine, (np.array(img.shape) - 1) / 2)
    return nib.affines.from_matvec(linear, center - linear @ ((np.array(shape) - 1) / 2))


def normalize(img: nib.Nifti1Image, shape, affine: np.ndarray) -> np.ndarray:
    """Resample directly onto the target grid and standardize foreground voxels."""
    data = np.asarray(img.dataobj)
    mapping = np.linalg.solve(img.affine, affine)
    ratio = nib.affines.voxel_sizes(mapping)
    sigma = np.sqrt(np.maximum(ratio**2 - 1, 0)) / 2
    foreground = data != 0
    filtered = ndimage.gaussian_filter(data, sigma) if sigma.any() else data
    output = ndimage.affine_transform(filtered, mapping, output_shape=shape, order=1)
    mask = ndimage.affine_transform(foreground, mapping, output_shape=shape, order=0)
    output[~mask] = 0
    values = output[mask]
    if not values.size:
        raise ValueError("No foreground in the target field of view.")
    low, high = np.percentile(values, CLIP)
    values = np.clip(values, low, high)
    std = values.std()
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Foreground has no usable intensity variation.")
    output[mask] = (values - values.mean()) / std
    z = output[mask]
    if not np.isfinite(z).all() or abs(z.mean()) > 1e-4 or abs(z.std() - 1) > 1e-4:
        raise ValueError("Invalid normalized intensities.")
    return output


def validate_output(path: Path, shape, affine: np.ndarray, digest: str) -> None:
    """Check both spatial transforms and the stored voxel values."""
    img = nib.load(path)
    header = img.header
    if img.shape != tuple(shape) or header.get_xyzt_units()[0] != "mm":
        raise ValueError("Incorrect output dimensions or units.")
    if check_affine(img.affine, header.get_zooms()) != "RAS":
        raise ValueError("Expected RAS+ output.")
    for form, code in (header.get_qform(coded=True), header.get_sform(coded=True)):
        if not code or not np.allclose(form, affine, atol=1e-4):
            raise ValueError("Incorrect output spatial transform.")
    data = img.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all() or data.min() >= 0 or data.max() <= 0:
        raise ValueError("Invalid output intensities.")
    if voxel_digest(data) != digest:
        raise ValueError("Processed voxel hash mismatch.")


def cached_digest(dest: Path, previous: dict | None, row: dict, shape, affine) -> str | None:
    if not previous or not dest.is_file():
        return None
    if any(previous.get(field) != row[field] for field in CACHE_FIELDS):
        return None
    digest = previous.get("processed_sha256")
    if not digest:
        return None
    try:
        validate_output(dest, shape, affine, digest)
    except IMAGE_ERRORS:
        return None
    return digest


def save_volume(dest: Path, data: np.ndarray, affine: np.ndarray, code: int) -> str:
    """Replace an existing volume only after the new file passes validation."""
    digest = voxel_digest(data)
    out = nib.Nifti1Image(data, affine)
    out.header.set_xyzt_units("mm")
    out.set_qform(affine, code)
    out.set_sform(affine, code)
    with NamedTemporaryFile(dir=dest.parent, suffix=".nii.gz", delete=False) as stream:
        temp = Path(stream.name)
    try:
        nib.save(out, temp)
        validate_output(temp, data.shape, affine, digest)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return digest


def process(
    img: nib.Nifti1Image, row: dict, dest: Path, shape, spacing_mm, previous: dict | None
) -> None:
    affine = target_grid(img, shape, spacing_mm)
    row.update(
        recipe=RECIPE,
        final_shape=vector(shape),
        final_spacing_mm=vector(nib.affines.voxel_sizes(affine)),
    )
    digest = cached_digest(dest, previous, row, shape, affine)
    if digest is None:
        data = normalize(img, shape, affine)
        code = row["sform_code"] or row["qform_code"]
        digest = save_volume(dest, data, affine, code)
        row["status"] = "PROCESSED"
    else:
        row["status"] = "REUSED"
    row.update(processed_sha256=digest, processed_path=str(dest), final_orientation="RAS")
