"""Check every HDR/IMG pair in an extracted MRI dataset and build a private offline viewer."""

import argparse
import csv
from pathlib import Path

from PIL import Image

from src.mri import (
    SCAN,
    SESSION,
    VOLUME_ERRORS,
    group_pairs,
    read_header,
    read_voxels,
    voxel_digest,
)
from src.preview import central_slices, render_viewer
from src.run_files import PROJECT as BASE

FIELDS = (
    "patient_id",
    "mri_id",
    "hdr_file",
    "img_file",
    "status",
    "error",
    "standard_mpr",
    "format",
    "magic",
    "header_dimensions",
    "shape",
    "spacing",
    "spatial_unit",
    "datatype",
    "bits_per_voxel",
    "byte_order",
    "vox_offset",
    "hdr_bytes",
    "img_bytes",
    "expected_voxel_bytes",
    "voxel_count",
    "voxel_min_raw",
    "voxel_max_raw",
    "duplicate_of",
    "voxel_sha256",
    "hdr_path",
    "img_path",
)


def find_pairs(root: Path) -> list[dict]:
    """Group by folder AND full stem. Retain orphans and conflicting variants."""
    groups = group_pairs(root.rglob("*"))

    def pair_order(group):
        # Prefer a standard acquisition as the duplicate reference within a session.
        path = (group["hdr"] or group["img"])[0]
        return path.parent, not SCAN.fullmatch(path.name), path.name

    return sorted(groups.values(), key=pair_order)


def describe_pair(group, root):
    sample = (group["hdr"] or group["img"])[0]
    session = next((p.name.upper() for p in sample.parents if SESSION.fullmatch(p.name)), "")
    row = dict.fromkeys(FIELDS, "")
    row.update(
        patient_id=session.rsplit("_MR", 1)[0],
        mri_id=session,
        status="FAIL",
        standard_mpr=bool(group["hdr"] and SCAN.fullmatch(group["hdr"][0].name)),
    )
    for kind, paths in group.items():
        row[kind + "_file"] = " | ".join(p.name for p in paths)
        row[kind + "_path"] = " | ".join(p.relative_to(root).as_posix() for p in paths)
    return row


def read_pair(group, row):
    for kind, paths in group.items():
        if len(paths) > 1:
            raise ValueError(f"Ambiguous {kind.upper()} files for the same name")
        if paths:
            row[kind + "_bytes"] = paths[0].stat().st_size
    if not group["hdr"]:
        raise ValueError("Missing HDR file")
    h = read_header(group["hdr"][0])
    row.update(
        format="NIfTI-1 pair" if h.magic == "ni1" else "Analyze-compatible pair",
        magic=h.magic,
        header_dimensions="x".join(map(str, h.dimensions)),
        shape="x".join(map(str, h.shape)),
        spacing="x".join(f"{s:.8g}" for s in h.spacing),
        spatial_unit=h.spatial_unit,
        datatype=h.dtype.name,
        bits_per_voxel=h.dtype.itemsize * 8,
        byte_order=h.byte_order,
        vox_offset=h.offset,
        expected_voxel_bytes=h.voxel_bytes,
        voxel_count=h.voxel_bytes // h.dtype.itemsize,
    )
    if not group["img"]:
        raise ValueError("Missing IMG file")
    volume = read_voxels(group["img"][0], h, exact_size=True)
    row.update(
        voxel_min_raw=volume.min().item(),
        voxel_max_raw=volume.max().item(),
        voxel_sha256=voxel_digest(volume),
        status="PASS",
    )
    return volume, h.spacing


def save_planes(volume, spacing, directory, number):
    """Display central planes in array order with a shared intensity window."""
    previews = []
    for axis, (pixels, width, height) in enumerate(central_slices(volume, spacing)):
        filename = f"{number:04d}_{axis + 1}.png"
        Image.fromarray(pixels).save(directory / filename, compress_level=2)
        previews.append(
            dict(
                src="previews/" + filename,
                width=width,
                height=height,
                index=volume.shape[axis] // 2 + 1,
                total=volume.shape[axis],
            )
        )
    return previews


def generate(root: Path, output: Path) -> list[dict]:
    root, output = root.resolve(), output.resolve()
    if not root.is_dir():
        raise ValueError(f"No extracted scan folder at {root}. Run run.py first or supply --root.")
    groups = find_pairs(root)
    if not groups:
        raise ValueError(f"No HDR or IMG files under {root}")
    previews = output / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    rows, seen = [], {}
    for number, group in enumerate(groups, 1):
        row = describe_pair(group, root)
        try:
            volume, spacing = read_pair(group, row)
        except VOLUME_ERRORS as exc:
            row["error"] = str(exc)
        else:
            key = (row["shape"], row["datatype"], row["voxel_sha256"])
            if key in seen:
                row["duplicate_of"] = seen[key]
            else:
                seen[key] = row["hdr_path"]
            row["planes"] = save_planes(volume, spacing, previews, number)
            del volume
        rows.append(row)
        if number % 50 == 0 or number == len(groups):
            print(f"Checked {number} / {len(groups)} entries", flush=True)

    with (output / "hdr_img_pairs.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    render_viewer("hdr_img.html", {"root": str(root), "rows": rows}, output / "index.html")
    passed = sum(r["status"] == "PASS" for r in rows)
    duplicates = sum(bool(row["duplicate_of"]) for row in rows)
    print(f"Valid pairs: {passed} | Errors: {len(rows) - passed} | Duplicates: {duplicates}")
    print(f"Viewer: {output / 'index.html'}\nTable:  {output / 'hdr_img_pairs.csv'}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=BASE / "data/extracted_cache",
        help="Extracted folder to search recursively",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE / "outputs/hdr_img",
        help="Private destination for HTML, CSV and PNG previews",
    )
    args = parser.parse_args()
    try:
        results = generate(args.root, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if any(row["status"] != "PASS" for row in results):
        raise SystemExit(1)
