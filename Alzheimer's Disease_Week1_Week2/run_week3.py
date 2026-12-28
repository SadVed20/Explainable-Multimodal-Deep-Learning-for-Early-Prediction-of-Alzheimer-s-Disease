"""Normalize OASIS-2 scans using the patient splits from Week 02."""

import argparse
import logging
import math
import shutil
import sys
from pathlib import Path

from src.archives import cache_path, prepare
from src.mri import SCAN
from src.partition import SPLITS
from src.run_files import OUTPUTS, PROJECT, latest_run
from src.week3_augmentation import DEFAULT_AUGMENTATION, Augmentation
from src.week3_mri_preprocessing import DEFAULT_SHAPE, IMAGE_ERRORS, load_source, process
from src.week3_verification import (
    export_and_verify,
    image_manifest,
    overlap,
    read_rows,
    read_week2,
    register_hash,
    report,
    visualize,
)

LOG = logging.getLogger("week3")
ARCHIVE = "OAS2_RAW_PART2.tar.gz"
CACHE = PROJECT / "data/extracted_cache"


def check_space(folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder).free
    LOG.info("Free space %.2f GiB, estimated requirement %.2f GiB", free / 2**30, needed / 2**30)
    if free < needed:
        raise OSError(f"Insufficient disk space in {folder}. Need {needed / 2**30:.2f} GiB.")


def part2_root(location: Path | None, clinical: dict) -> Path:
    """Look up known session IDs before extracting a local archive."""
    homes = (
        PROJECT / "data",
        PROJECT / "data/input",
        PROJECT,
        PROJECT.parent,
        Path.home() / "Downloads",
    )
    if location and location.is_file():
        if location.name.upper() != ARCHIVE.upper():
            raise ValueError(f"Expected {ARCHIVE}.")
        roots = [cache_path(location, CACHE), location.parent / "OAS2_RAW_PART2"]
    elif location:
        roots = [location]
    else:
        roots = [*(p / "OAS2_RAW_PART2" for p in homes), *CACHE.glob("OAS2_RAW_PART2*")]
    for root in roots:
        if not root.is_dir():
            continue
        if "OAS2_RAW_PART1" in str(root).upper():
            raise ValueError("Part 1 cannot be used as the Part 2 source.")
        for candidate in (root / "OAS2_RAW_PART2", root):
            if candidate.is_dir() and any((candidate / mid / "RAW").is_dir() for mid in clinical):
                return candidate
    archives = [location] if location else [p / ARCHIVE for p in homes]
    archive = next((p for p in archives if p.is_file() and p.name.upper() == ARCHIVE.upper()), None)
    if not archive:
        raise FileNotFoundError(
            f"No local {ARCHIVE} or extracted Part 2 sessions. Supply --part2 PATH. "
            "Use --source week2 only to process the existing Week 02 MRI manifests."
        )
    CACHE.mkdir(parents=True, exist_ok=True)
    check_space(CACHE, 3 * archive.stat().st_size + 1024**3)
    extracted = prepare(PROJECT / "data/input", CACHE, archive.resolve())[-1]
    nested = extracted / "OAS2_RAW_PART2"
    return nested if nested.is_dir() else extracted


def select_acquisition(folder: Path, paired: dict | None) -> Path:
    """Keep the Week 02 filename when the archive has moved."""
    if paired:
        return folder / Path(paired["mri_path"]).name
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if SCAN.fullmatch(path.name) and path.is_file():
                return path
    # Keep the missing acquisition in the session audit.
    return folder


def select_sessions(
    week2: Path, source: str, location: Path | None = None
) -> tuple[dict, dict, str]:
    clinical, selected, hashes = read_week2(week2)
    if source == "week2":
        scope = "Week 02 image manifests"
        if selected and all("OAS2_RAW_PART1" in r["mri_path"].upper() for r in selected.values()):
            scope = "OASIS-2 Part 1 (Week 02 image manifests)"
        return selected, hashes, scope

    paired = {mid: r for mid, r in selected.items() if "OAS2_RAW_PART2" in r["mri_path"].upper()}
    if paired and location is None:
        return paired, hashes, "OASIS-2 Part 2 (Week 02 image manifests)"

    root = part2_root(location, clinical)
    sessions = {}
    for mid, row in clinical.items():
        folder = root / mid / "RAW"
        if not row["target"] or not folder.parent.is_dir():
            continue
        chosen = select_acquisition(folder, paired.get(mid))
        sessions[mid] = dict(
            row,
            mri_path=str(chosen.resolve()),
            voxel_sha256=paired.get(mid, {}).get("voxel_sha256", ""),
        )
    return sessions, hashes, "OASIS-2 Part 2 (Week 02 clinical visits)"


def prepare_one(original: dict, hashes: dict, dest: Path, shape, spacing, previous) -> dict:
    row = {k: original[k] for k in ("patient_id", "mri_id", "split", "target", "mri_path")}
    row.update(stage=original.get("stage", ""), augmented=False, orientation_status="NOT_CHECKED")
    try:
        path = Path(row["mri_path"])
        if not path.is_file():
            raise FileNotFoundError(f"Missing MRI acquisition at {path}")
        try:
            img = load_source(path, row)
        finally:
            if row.get("voxel_sha256"):
                register_hash(hashes, row["voxel_sha256"], row["split"])
        if original.get("voxel_sha256") and row["voxel_sha256"] != original["voxel_sha256"]:
            raise ValueError("Source voxel hash differs from Week 02.")
        process(img, row, dest, shape, spacing, previous)
    except IMAGE_ERRORS as exc:
        row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        LOG.warning("%s | %s", row["mri_id"], row["error"])
    return row


def execute(
    run: Path,
    out: Path,
    *,
    source: str = "part2",
    location: Path | None = None,
    shape=DEFAULT_SHAPE,
    spacing: float | None = None,
    smoke: bool = False,
    preview: bool = True,
    config: Augmentation = DEFAULT_AUGMENTATION,
) -> int:
    """Return the number of excluded scans. A partition violation stops the run."""
    if len(shape) != 3 or min(shape) < 2 or math.prod(shape) > 128 * 1024**2:
        raise ValueError("Provide three positive spatial dimensions, each at least 2.")
    if spacing is not None and (not math.isfinite(spacing) or spacing <= 0):
        raise ValueError("Target spacing must be positive and finite.")
    sessions, hashes, scope = select_sessions(run / "week2", source, location)
    if not sessions:
        raise ValueError("No matching labeled Week 02 MRI sessions in this source.")
    overlap(sessions.values())
    if smoke:
        sample = {}
        for row in sessions.values():
            sample.setdefault(row["split"], row)
        sessions = {r["mri_id"]: r for r in sample.values()}
        scope += " / smoke test"
    LOG.info("%s | %d sessions | %s", scope, len(sessions), run.name)
    out = out.resolve()
    images, manifests = out / "processed_mri" / source, out / "manifests"
    for folder in (images, manifests, out / "visualizations", out / "reports", out / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    previous = {}
    for split in SPLITS:
        file = image_manifest(manifests, split)
        if file.is_file():
            previous.update((r["mri_id"], r) for r in read_rows(file))
    destinations = {mid: images / f"{mid}.nii.gz" for mid in sessions}
    pending = sum(not p.is_file() for p in destinations.values())
    # Allow for one temporary float32 volume and the report files.
    volume_bytes = math.prod(shape) * 4 + 4096
    check_space(out, (pending + 1) * volume_bytes + 32 * 1024**2)

    rows, processed = [], {}
    for index, (mid, original) in enumerate(sessions.items(), 1):
        row = prepare_one(original, hashes, destinations[mid], shape, spacing, previous.get(mid))
        if row["status"] != "FAILED":
            register_hash(processed, row["processed_sha256"], row["split"])
        rows.append(row)
        if index == 1 or index % 10 == 0 or index == len(sessions):
            LOG.info("Checked %d/%d sessions", index, len(sessions))

    valid, checks = export_and_verify(manifests, rows, sessions, shape)
    preview_id = visualize(out / "visualizations", valid, config, preview)
    path = report(out, checks, run=run, source=scope, config=config, preview_id=preview_id)
    LOG.info("Verified %d/%d images. Report: %s", len(valid), len(rows), path)
    if not valid:
        raise ValueError("No valid volumes. See manifests/preprocessing_errors.csv.")
    return len(rows) - len(valid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Existing Week 01/02 run directory")
    parser.add_argument(
        "--source",
        choices=("part2", "week2"),
        default="part2",
        help="Part 2 (default), or only the exact Week 02 image manifests",
    )
    parser.add_argument("--part2", type=Path, help="Local Part 2 archive or extracted directory")
    parser.add_argument("--shape", type=int, nargs=3, default=DEFAULT_SHAPE)
    parser.add_argument(
        "--spacing-mm", type=float, help="Fixed isotropic spacing instead of auto-fit"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="One visit per split in a separate folder"
    )
    parser.add_argument(
        "--no-preview", action="store_true", help="Skip training augmentation preview"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_AUGMENTATION.seed)
    args = parser.parse_args()
    if args.source == "week2" and args.part2:
        parser.error("Use --part2 with the part2 source only.")
    out = OUTPUTS / "week3"
    if args.smoke:
        out /= "smoke"
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(out / "logs/week3.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    try:
        errors = execute(
            args.run or latest_run(),
            out,
            source=args.source,
            location=args.part2,
            shape=tuple(args.shape),
            spacing=args.spacing_mm,
            smoke=args.smoke,
            preview=not args.no_preview,
            config=Augmentation(seed=args.seed),
        )
    except Exception as exc:
        LOG.error("Week 03 stopped: %s", exc)
        return 1
    if errors:
        LOG.warning("%d excluded scans. Review manifests/preprocessing_errors.csv.", errors)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
