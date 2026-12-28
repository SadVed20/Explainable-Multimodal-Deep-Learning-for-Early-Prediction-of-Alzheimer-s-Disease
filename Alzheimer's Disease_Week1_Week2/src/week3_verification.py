"""Check MRI manifests against Week 02 and summarize the resulting cohort."""

import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np

from .mri import SESSION
from .partition import SPLITS
from .run_files import OUTPUTS, write_json
from .week3_augmentation import Augmentation, augment_training
from .week3_mri_preprocessing import CLIP, load_source, vector

COLUMNS = (
    "patient_id",
    "mri_id",
    "split",
    "target",
    "stage",
    "mri_path",
    "processed_path",
    "original_shape",
    "final_shape",
    "original_spacing_mm",
    "final_spacing_mm",
    "qform_code",
    "sform_code",
    "original_orientation",
    "final_orientation",
    "orientation_status",
    "status",
    "voxel_sha256",
    "header_sha256",
    "processed_sha256",
    "augmented",
    "recipe",
    "error",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows, columns) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class LeakageError(RuntimeError):
    """A split violation invalidates the whole run, even if one scan also failed QC."""


def register_hash(owners: dict, digest: str, split: str) -> None:
    if not digest:
        raise ValueError("Missing MRI content hash.")
    owner = owners.setdefault(digest, split)
    if owner != split:
        raise LeakageError(f"Identical MRI content crosses {owner} and {split} partitions.")


def read_week2(week2: Path) -> tuple[dict, dict, dict]:
    """Cross-check all published assignments, selected sessions and acquisition hashes."""
    patients = {}
    for row in read_rows(week2 / "patient_split.csv"):
        pid, split = row["patient_id"], row["split"]
        if not pid or pid in patients or split not in SPLITS:
            raise LeakageError(f"Duplicate or invalid Week 02 patient assignment: {pid}")
        patients[pid] = split

    def check_assignment(row):
        pid, mid = row["patient_id"], row["mri_id"]
        if not SESSION.fullmatch(mid) or mid.rsplit("_MR", 1)[0] != pid:
            raise ValueError(f"Invalid Week 02 subject/session pair: {pid}, {mid}")
        if patients.get(pid) != row["split"]:
            raise LeakageError(f"Week 02 patient split mismatch for {mid}.")

    clinical = {}
    for row in read_rows(week2 / "clinical_all_visits_with_split.csv"):
        check_assignment(row)
        if row["mri_id"] in clinical:
            raise ValueError("Duplicate Week 02 clinical session.")
        clinical[row["mri_id"]] = row
    hashes = {}
    for row in read_rows(week2 / "mri_acquisitions_with_split.csv"):
        if row["split"]:
            check_assignment(row)
            register_hash(hashes, row["voxel_sha256"], row["split"])
    selected = {}
    for split in SPLITS:
        for row in read_rows(week2 / f"{split}.csv"):
            check_assignment(row)
            mid = row["mri_id"]
            if row["split"] != split or mid in selected:
                raise LeakageError(f"Duplicate or misplaced Week 02 session: {mid}")
            if mid not in clinical or float(row["target"]) != float(clinical[mid]["target"]):
                raise ValueError(f"Week 02 label mismatch for {mid}.")
            register_hash(hashes, row["voxel_sha256"], split)
            selected[mid] = row
    return clinical, selected, hashes


def overlap(rows) -> dict[str, int]:
    ids = {s: {r["patient_id"] for r in rows if r["split"] == s} for s in SPLITS}
    counts = {f"{a}_vs_{b}": len(ids[a] & ids[b]) for a, b in combinations(SPLITS, 2)}
    if any(counts.values()):
        raise LeakageError(f"Patient overlap between partitions: {counts}")
    return counts


def image_manifest(folder: Path, split: str) -> Path:
    return folder / f"{split}_image_manifest.csv"


def patient_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["patient_id"]].append(row)
    for pid, sessions in sorted(groups.items()):
        fields = ("mri_id", "target", "mri_path", "processed_path", "status", "voxel_sha256")
        summary = [{key: r.get(key, "") for key in fields} for r in sessions]
        yield dict(
            patient_id=pid,
            split=sessions[0]["split"],
            eligible_sessions=len(sessions),
            valid_images=sum(bool(r.get("processed_path")) for r in sessions),
            sessions=json.dumps(summary, separators=(",", ":")),
        )


def export_and_verify(folder: Path, rows: list[dict], expected: dict, shape) -> tuple[list, dict]:
    """Verify identities before writing, then check the files used by downstream code."""
    checks = verify_sessions(rows, expected)
    failed = [r for r in rows if r["status"] == "FAILED"]
    write_rows(folder / "preprocessing_errors.csv", failed, COLUMNS)
    write_rows(folder / "orientation_checks.csv", rows, COLUMNS)
    write_rows(
        folder / "patient_image_manifest.csv",
        patient_rows(rows),
        ("patient_id", "split", "eligible_sessions", "valid_images", "sessions"),
    )
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split and r["status"] != "FAILED"]
        write_rows(image_manifest(folder, split), subset, COLUMNS)
    return verify_manifests(folder, rows, checks, shape)


def verify_sessions(rows: list[dict], expected: dict) -> dict:
    if len(rows) != len(expected) or {r["mri_id"] for r in rows} != expected.keys():
        raise ValueError("Session coverage differs from the selected Week 02 visits.")
    fields = ("patient_id", "target", "split", "mri_path")
    unchanged = all(r[k] == expected[r["mri_id"]][k] for r in rows for k in fields)
    if not unchanged:
        raise LeakageError("Changed session identity, path, partition or label.")
    return {"patient_overlap": overlap(rows), "week2_assignments_preserved": unchanged}


def verify_manifests(folder: Path, rows: list[dict], checks: dict, shape) -> tuple[list, dict]:
    valid = []
    partitions = {}
    for split in SPLITS:
        path = image_manifest(folder, split)
        attempted = [r for r in rows if r["split"] == split]
        subset = [r for r in attempted if r["status"] != "FAILED"]
        exported = read_rows(path)
        if len(exported) != len(subset):
            raise ValueError(f"Incomplete {split} export.")
        for r, original in zip(exported, subset, strict=True):
            if any(r[k] != str(original.get(k, "")) for k in COLUMNS):
                raise ValueError(f"Mismatch after reading {path.name}.")
            if r["split"] != split:
                raise LeakageError(f"Unexpected partition in {path.name}.")
            if r["final_shape"] != vector(shape) or r["final_orientation"] != "RAS":
                raise ValueError(f"Unexpected output dimensions or orientation in {path.name}.")
            if not all(Path(r[k]).is_file() for k in ("mri_path", "processed_path")):
                raise FileNotFoundError(f"Broken path for {r['mri_id']}.")
        valid.extend(exported)
        partitions[split] = {
            "patients": len({r["patient_id"] for r in attempted}),
            "usable_patients": len({r["patient_id"] for r in exported}),
            "sessions": len(attempted),
            "usable": len(exported),
            "reused": sum(r["status"] == "REUSED" for r in exported),
            "failed": len(attempted) - len(exported),
        }

    augmented = [r for r in valid if r["augmented"] != "False"]
    duplicates = sum(cross_split_hashes(valid, key) for key in ("voxel_sha256", "processed_sha256"))
    if duplicates or augmented:
        raise LeakageError(f"Found {duplicates} shared hashes and {len(augmented)} augmented rows.")
    checks.update(
        partitions=partitions,
        attempted=len(rows),
        valid_images=len(valid),
        patients=len({r["patient_id"] for r in valid}),
        failed=len(rows) - len(valid),
        statuses=Counter(r["status"] for r in rows),
        orientation_checks=Counter(r["orientation_status"] for r in rows),
        source_orientations=Counter(r["original_orientation"] for r in valid),
        target_shape=shape,
        spacing_mm=sorted({float(r["final_spacing_mm"].split("x")[0]) for r in valid}),
        cross_partition_identical_images=duplicates,
        augmented_validation_or_test_images=sum(r["split"] != "train" for r in augmented),
    )
    return valid, checks


def cross_split_hashes(rows: list[dict], key: str) -> int:
    owners = defaultdict(set)
    for row in rows:
        if not row[key]:
            raise ValueError(f"Missing {key} for {row['mri_id']}.")
        owners[row[key]].add(row["split"])
    return sum(len(splits) > 1 for splits in owners.values())


def save_figure(fig, folder, name):
    fig.savefig(folder / name, dpi=150, bbox_inches="tight")
    fig.clear()


def plot_views(folder, filename, title, images):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 6), layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="#173750")
    axes = fig.subplots(2, 3)
    for i, (label, data, spacing) in enumerate(images):
        lo, hi = np.percentile(data[data != 0], CLIP)
        for j, (axis, plane) in enumerate(((2, "Axial"), (0, "Sagittal"), (1, "Coronal"))):
            ax = axes[i, j]
            pixels = np.take(data, data.shape[axis] // 2, axis=axis).T
            dx, dy = np.delete(spacing, axis)
            ax.imshow(
                np.ma.masked_equal(pixels, 0),
                cmap="gray",
                origin="lower",
                vmin=lo,
                vmax=hi,
                aspect=dy / dx,
                interpolation="nearest",
            )
            ax.set_facecolor("black")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(plane)
            if j == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold")
    save_figure(fig, folder, filename)


def visualize(folder: Path, valid: list[dict], config: Augmentation, preview: bool) -> str | None:
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUTS / ".matplotlib"))
    from matplotlib.figure import Figure

    counts = {s: [r for r in valid if r["split"] == s] for s in SPLITS}
    fig = Figure(figsize=(8, 3.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, title, key in zip(
        axes, ("Patients", "Usable sessions"), ("patient_id", "mri_id"), strict=True
    ):
        totals = [len({r[key] for r in part}) for part in counts.values()]
        bars = ax.bar(SPLITS, totals, color=["#18537a", "#139188", "#da8732"], width=0.65)
        ax.bar_label(bars, padding=3)
        ax.set_ylim(0, max(totals) * 1.18 + 1)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, folder, "distribution.png")
    if not valid:
        return None
    example = counts["train"][0] if counts["train"] else valid[0]
    src = load_source(Path(example["mri_path"]), {})
    dst = nib.load(example["processed_path"])
    raw, data = np.asarray(src.dataobj), dst.get_fdata(dtype=np.float32)
    original = ("Original", raw, src.header.get_zooms())
    normalized = ("Normalized", data, dst.header.get_zooms())
    plot_views(
        folder,
        "normalization.png",
        "Central slices before and after normalization",
        [original, normalized],
    )
    fig = Figure(figsize=(9, 3.5), layout="constrained")
    for ax, (label, volume, _), color in zip(
        fig.subplots(1, 2), (original, normalized), ("#18537a", "#139188"), strict=True
    ):
        ax.hist(volume[volume != 0], bins=100, color=color)
        ax.set_title(f"{label} foreground", loc="left", fontweight="bold")
        ax.set_xlabel("Source intensity" if label == "Original" else "Z-score")
        ax.set_ylabel("Voxels")
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, folder, "histogram.png")
    if preview and counts["train"]:
        sample, parent = augment_training(data, example, config=config)
        if any(parent[k] != example[k] for k in ("patient_id", "mri_id", "split", "target")):
            raise LeakageError("Augmentation changed training metadata.")
        plot_views(
            folder,
            "augmentation.png",
            f"Training sample (seed {config.seed})",
            [normalized, ("Augmented", sample, dst.header.get_zooms())],
        )
        return parent["mri_id"]
    return None


def report(
    out: Path, checks: dict, *, run: Path, source: str, config: Augmentation, preview_id: str | None
) -> Path:
    """Render the same verified counts to JSON and Markdown."""
    results = out / "reports"
    summary = dict(
        checks,
        source=source,
        week2_run=str(run),
        training_preview=preview_id,
        augmentation=asdict(config),
    )
    write_json(results / "verification.json", summary)

    table = "\n".join(
        f"| {split} | {part['patients']} | {part['usable_patients']} | {part['sessions']} "
        f"| {part['usable']} | {part['reused']} | {part['failed']} |"
        for split, part in checks["partitions"].items()
    )
    shape = " × ".join(map(str, checks["target_shape"]))
    sizes = checks["spacing_mm"]
    spacing = "unavailable"
    if sizes:
        spacing = (
            f"{sizes[0]:.4g} mm" if len(sizes) == 1 else f"{sizes[0]:.4g} to {sizes[-1]:.4g} mm"
        )
    orientations = ", ".join(
        f"{code} to RAS+ ({count})" for code, count in sorted(checks["source_orientations"].items())
    )
    qc = checks["orientation_checks"]
    shared = ", ".join(
        f"{pair.replace('_vs_', '/')} ({count})"
        for pair, count in checks["patient_overlap"].items()
    )
    figures = ["![Patients and sessions by split](../visualizations/distribution.png)"]
    if checks["valid_images"]:
        figures.extend(
            [
                "![Central slices](../visualizations/normalization.png)",
                "![Foreground intensities](../visualizations/histogram.png)",
            ]
        )
    if preview_id:
        figures.append(f"![Training preview for {preview_id}](../visualizations/augmentation.png)")
    plots = "\n\n".join(figures)

    text = f"""# Week 03 - MRI preprocessing

{source} from `{run.name}`

**{checks["valid_images"]} of {checks["attempted"]} sessions passed** across
{checks["patients"]} patients. Each session retains its Week 02 split and same-visit CDR label.

| Split | Patients | With usable scans | Sessions | Passed | Reused | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

## Image checks

| Check | Result |
| --- | --- |
| Output shape | {shape} |
| Isotropic voxel size | {spacing} |
| Reorientation | {orientations or "No usable scans"} |
| Orientation metadata | {qc.get("PASS", 0)} passed, {qc.get("FLAGGED", 0)} flagged, {qc.get("NOT_CHECKED", 0)} unchecked |
| Shared patients | {shared} |
| Shared voxel hashes across splits | {checks["cross_partition_identical_images"]} |
| Augmented validation or test scans | {checks["augmented_validation_or_test_images"]} |

Each output was reopened to check its spatial transforms, dimensions, finite intensities and
voxel hash. [Orientation checks](../manifests/orientation_checks.csv) include every selected
session. [Preprocessing errors](../manifests/preprocessing_errors.csv) list exclusions.

The resampling grid preserves the scan center. Intensities are clipped at the {CLIP[0]} and
{CLIP[1]} percentiles and standardized per scan. Zero background stays zero. The nonzero mask
can include scanner noise. Exact hashes cannot detect near-duplicates.

## Training augmentation

`augment_training` applies transforms on demand with seed {config.seed}. Rotation is limited to
{config.degrees:g}° and translation to {config.translation:g} voxels per axis. Uniform scaling
ranges from {1 - config.scale_delta:.2f} to {1 + config.scale_delta:.2f}. Intensity gain varies by
up to {config.gain_delta:.1%}, with Gaussian noise SD {config.noise_sd:g}. No flips are applied.

## Visual review

Slices use physical aspect ratios and separate contrast windows. Review the full volumes
for anatomical and clinical quality before use.

{plots}
"""
    path = results / "WEEK3_REPORT.md"
    path.write_text(text, encoding="utf-8")
    return path
