"""Basic technical QC for raw OASIS-2 NIfTI-1 T1 acquisitions.
Reads full voxel payload, not just header; does not certify clinical quality.
"""
import gzip
import hashlib
import re
import struct
from pathlib import Path
import numpy as np

SESSION = re.compile(r'OAS2_\d+_MR\d+', re.I)
SCAN = re.compile(r'mpr[-_]?\d+(?:\.nifti)?\.(?:hdr(?:\.gz)?|nii(?:\.gz)?)$', re.I)
DTYPES = {2:'u1', 4:'i2', 8:'i4', 16:'f4', 64:'f8', 256:'i1', 512:'u2', 768:'u4', 1024:'i8', 1280:'u8'}


def read_bytes(path):
    return gzip.open(path, 'rb') if path.name.lower().endswith('.gz') else path.open('rb')


def load_volume(path: Path):
    """Read validated raw voxel values in storage order, with axis 0 fastest."""
    with read_bytes(path) as f:
        h = f.read(348)
    if len(h) != 348:
        raise ValueError('Truncated header')
    endian = next((e for e in ('<','>') if struct.unpack_from(e+'i', h)[0] == 348), None)
    if endian is None:
        raise ValueError('Not a NIfTI-1/Analyze header')
    dims = struct.unpack_from(endian+'8h', h, 40)
    if not 3 <= dims[0] <= 7 or any(x <= 0 for x in dims[1:dims[0]+1]):
        raise ValueError('Invalid dimensions')
    shape = dims[1:4]
    if any(x < 2 for x in shape) or any(x != 1 for x in dims[4:dims[0]+1]):
        raise ValueError('Expected a single 3D volume')
    code, bits = struct.unpack_from(endian+'2h', h, 70)
    if code not in DTYPES:
        raise ValueError(f'Unsupported datatype {code}')
    dtype = np.dtype(endian+DTYPES[code])
    if bits != dtype.itemsize*8:
        raise ValueError('Inconsistent bit depth')
    spacing = struct.unpack_from(endian+'8f', h, 76)[1:4]
    if not all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError('Invalid voxel spacing')
    offset, slope, intercept = struct.unpack_from(endian+'3f', h, 108)
    if not np.isfinite(offset) or offset < 0 or offset != int(offset):
        raise ValueError('Invalid voxel offset')
    single = path.name.lower().endswith(('.nii','.nii.gz'))
    magic = h[344:348]
    if single:
        if magic != b'n+1\x00' or offset < 352:
            raise ValueError('Invalid single-file NIfTI')
        payload = path
    else:
        if magic not in (b'ni1\x00', b'\x00'*4):
            raise ValueError('Unsupported paired header magic')
        base = re.sub(r'\.hdr(?:\.gz)?$', '', str(path), flags=re.I)
        payload = next((p for p in (Path(base+'.img'), Path(base+'.img.gz')) if p.is_file()), None)
        if payload is None:
            raise FileNotFoundError('Companion IMG file is missing')
    count = int(np.prod(shape, dtype=np.int64))
    if count*dtype.itemsize > 512*1024**2:
        raise ValueError('Unexpectedly large volume')
    with read_bytes(payload) as f:
        f.seek(int(offset))
        raw = f.read(count*dtype.itemsize)
    if len(raw) != count*dtype.itemsize:
        raise ValueError('Truncated voxel payload')
    arr = np.frombuffer(raw, dtype=dtype)
    if not np.isfinite(arr).all() or arr.min() == arr.max():
        raise ValueError('Nonfinite or constant voxel data')
    if magic in (b'ni1\x00', b'n+1\x00') and not np.isnan(slope) and slope != 0 and (not np.isfinite(slope) or not np.isfinite(intercept)):
        raise ValueError('Invalid intensity scaling')
    return arr.reshape(shape, order='F'), spacing


def inspect_volume(path: Path):
    volume, spacing = load_volume(path)
    shape = volume.shape
    arr = volume.ravel(order='F')
    dtype = arr.dtype
    # Canonical little endian voxel bytes for exact duplicate detection.
    digest = hashlib.sha256(arr.astype(dtype.newbyteorder('<'), copy=False).tobytes()).hexdigest()
    return {'shape': 'x'.join(map(str,shape)), 'voxel_size_mm': 'x'.join(f'{x:.5g}' for x in spacing),
            'voxel_sha256': digest, 'voxel_min_raw': float(arr.min()), 'voxel_max_raw': float(arr.max())}


def inventory(roots):
    rows = []
    seen = set()
    for root in roots:
        for folder in sorted(root.rglob('*')):
            if not folder.is_dir() or not SESSION.fullmatch(folder.name):
                continue
            session = folder.name.upper()
            subject = session.rsplit('_MR',1)[0]
            raw = folder / 'RAW'
            paths = sorted(p for p in raw.iterdir() if p.is_file() and SCAN.fullmatch(p.name)) if raw.is_dir() else []
            if not paths:
                rows.append(dict(patient_id=subject, mri_id=session, mri_path=str(folder.resolve()), qc='FAIL', error='No supported RAW MPRAGE headers'))
            for p in paths:
                if p.resolve() in seen:
                    continue
                seen.add(p.resolve())
                row = dict(patient_id=subject, mri_id=session, mri_path=str(p.resolve()), acquisition=p.name, qc='PASS', error='')
                try:
                    row.update(inspect_volume(p))
                except Exception as exc:
                    row.update(qc='FAIL', error=str(exc))
                rows.append(row)
            if len(rows) and len(rows)%100 < len(paths):
                print(f'Inspected {len(rows)} MRI entries', flush=True)
    return rows
