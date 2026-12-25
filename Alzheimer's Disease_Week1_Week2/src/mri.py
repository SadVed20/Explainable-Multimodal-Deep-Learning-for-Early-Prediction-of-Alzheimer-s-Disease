"""Decode and validate raw OASIS-2 T1 volumes in storage order."""

import gzip
import hashlib
import re
import struct
import zlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SESSION = re.compile(r"OAS2_\d+_MR\d+", re.I)
SCAN = re.compile(r"mpr[-_]?\d+(?:\.nifti)?\.(?:hdr(?:\.gz)?|nii(?:\.gz)?)$", re.I)
PAIR_FILE = re.compile(r"(.+)\.(hdr|img)(?:\.gz)?$", re.I)
VOLUME_ERRORS = (OSError, ValueError, OverflowError, EOFError, zlib.error)
DTYPES = {
    2: "u1",
    4: "i2",
    8: "i4",
    16: "f4",
    64: "f8",
    256: "i1",
    512: "u2",
    768: "u4",
    1024: "i8",
    1280: "u8",
}


def group_pairs(paths: Iterable[Path]):
    """Match the complete filename stem within each directory, retaining orphans."""
    groups = defaultdict(lambda: {"hdr": [], "img": []})
    for path in sorted(paths):
        match = PAIR_FILE.fullmatch(path.name)
        if match and path.is_file():
            groups[path.parent, match[1].casefold()][match[2].lower()].append(path)
    return groups


def pair_files(path: Path) -> tuple[Path, Path]:
    match = PAIR_FILE.fullmatch(path.name)
    if not match:
        raise ValueError(f"Expected an HDR or IMG file: {path.name}")
    group = group_pairs(path.parent.iterdir())[path.parent, match[1].casefold()]
    for kind, paths in group.items():
        if not paths:
            raise FileNotFoundError(f"Companion {kind.upper()} file is missing")
        if len(paths) > 1:
            raise ValueError(f"Ambiguous {kind.upper()} files for {match[1]}")
    return group["hdr"][0], group["img"][0]


def read_bytes(path: Path):
    return gzip.open(path, "rb") if path.name.lower().endswith(".gz") else path.open("rb")


@dataclass(frozen=True)
class VolumeHeader:
    dimensions: tuple[int, ...]
    spacing: tuple[float, float, float]
    dtype: np.dtype
    offset: int
    byte_order: str
    magic: str
    spatial_unit: str

    @property
    def shape(self):
        return self.dimensions[:3]

    @property
    def voxel_bytes(self):
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize


def read_header(path: Path) -> VolumeHeader:
    """Decode the 348-byte header independently of any companion image."""
    with read_bytes(path) as f:
        h = f.read(348)
    if len(h) != 348:
        raise ValueError("Truncated header")
    endian = next((e for e in ("<", ">") if struct.unpack_from(e + "i", h)[0] == 348), None)
    if endian is None:
        raise ValueError("Not a NIfTI-1/Analyze header")
    dims = struct.unpack_from(endian + "8h", h, 40)
    if not 3 <= dims[0] <= 7 or any(x <= 0 for x in dims[1 : dims[0] + 1]):
        raise ValueError("Invalid dimensions")
    shape = dims[1:4]
    if any(x < 2 for x in shape) or any(x != 1 for x in dims[4 : dims[0] + 1]):
        raise ValueError("Expected a single 3D volume")
    code, bits = struct.unpack_from(endian + "2h", h, 70)
    if code not in DTYPES:
        raise ValueError(f"Unsupported datatype {code}")
    dtype = np.dtype(endian + DTYPES[code])
    if bits != dtype.itemsize * 8:
        raise ValueError("Inconsistent bit depth")
    spacing = struct.unpack_from(endian + "8f", h, 76)[1:4]
    if not all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError("Invalid voxel spacing")
    offset, slope, intercept = struct.unpack_from(endian + "3f", h, 108)
    if not np.isfinite(offset) or offset < 0 or offset != int(offset):
        raise ValueError("Invalid voxel offset")
    single = path.name.lower().endswith((".nii", ".nii.gz"))
    magic = h[344:348]
    if single and (magic != b"n+1\x00" or offset < 352):
        raise ValueError("Invalid single-file NIfTI")
    if not single and magic not in (b"ni1\x00", b"\x00" * 4):
        raise ValueError("Unsupported paired header magic")
    unit = "unknown"
    if magic in (b"ni1\x00", b"n+1\x00"):
        unit = {1: "m", 2: "mm", 3: "um"}.get(h[123] & 7, "unknown")
        if (
            not np.isnan(slope)
            and slope != 0
            and (not np.isfinite(slope) or not np.isfinite(intercept))
        ):
            raise ValueError("Invalid intensity scaling")
    header = VolumeHeader(
        dimensions=dims[1 : dims[0] + 1],
        spacing=spacing,
        dtype=dtype,
        offset=int(offset),
        byte_order="little" if endian == "<" else "big",
        magic=magic.rstrip(b"\0").decode("ascii"),
        spatial_unit=unit,
    )
    if header.voxel_bytes > 512 * 1024**2:
        raise ValueError("Unexpectedly large volume")
    return header


def read_voxels(payload: Path, header: VolumeHeader, *, exact_size: bool = True) -> np.ndarray:
    """Load the image described by header, including validation of raw values."""
    size = header.voxel_bytes
    with read_bytes(payload) as f:
        f.seek(header.offset)
        raw = f.read(size)
        if len(raw) != size:
            raise ValueError(f"Truncated voxel payload (expected {size} bytes, read {len(raw)})")
        if exact_size and f.read(1):
            raise ValueError("Extra data after expected voxel payload")
    arr = np.frombuffer(raw, dtype=header.dtype)
    if not np.isfinite(arr).all() or arr.min() == arr.max():
        raise ValueError("Nonfinite or constant voxel data")
    return arr.reshape(header.shape, order="F")


def load_volume(path: Path) -> tuple[np.ndarray, tuple[float, ...]]:
    """Load a single-file image or either half of a paired image."""
    if path.name.lower().endswith((".nii", ".nii.gz")):
        header_path = payload = path
    else:
        header_path, payload = pair_files(path)
    header = read_header(header_path)
    volume = read_voxels(payload, header, exact_size=header.magic != "n+1")
    return volume, header.spacing


def voxel_digest(volume: np.ndarray) -> str:
    """Hash the canonical little-endian voxel bytes used by the Week 1 inventory."""
    arr = volume.ravel(order="F")
    return hashlib.sha256(arr.astype(arr.dtype.newbyteorder("<"), copy=False)).hexdigest()


def inspect_volume(path: Path):
    volume, spacing = load_volume(path)
    shape = volume.shape
    arr = volume.ravel(order="F")
    return {
        "shape": "x".join(map(str, shape)),
        "voxel_size_mm": "x".join(f"{x:.5g}" for x in spacing),
        "voxel_sha256": voxel_digest(volume),
        "voxel_min_raw": float(arr.min()),
        "voxel_max_raw": float(arr.max()),
    }


def inventory(roots: Iterable[Path]) -> list[dict]:
    rows = []
    seen = set()
    for root in roots:
        for folder in sorted(root.rglob("*")):
            if not SESSION.fullmatch(folder.name) or not folder.is_dir():
                continue
            session = folder.name.upper()
            subject = session.rsplit("_MR", 1)[0]
            raw = folder / "RAW"
            paths = (
                sorted(p for p in raw.iterdir() if p.is_file() and SCAN.fullmatch(p.name))
                if raw.is_dir()
                else []
            )
            if not paths:
                rows.append(
                    dict(
                        patient_id=subject,
                        mri_id=session,
                        mri_path=str(folder.resolve()),
                        qc="FAIL",
                        error="No supported RAW MPRAGE headers",
                    )
                )
            for p in paths:
                p = p.resolve()
                if p in seen:
                    continue
                seen.add(p)
                row = dict(
                    patient_id=subject,
                    mri_id=session,
                    mri_path=str(p),
                    acquisition=p.name,
                    qc="PASS",
                    error="",
                )
                try:
                    row.update(inspect_volume(p))
                except VOLUME_ERRORS as exc:
                    row.update(qc="FAIL", error=str(exc))
                rows.append(row)
            if len(rows) and len(rows) % 100 < len(paths):
                print(f"Inspected {len(rows)} MRI entries", flush=True)
    return rows
