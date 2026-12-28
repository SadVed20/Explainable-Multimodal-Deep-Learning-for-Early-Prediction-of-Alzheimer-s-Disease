"""Build one visit-level dataset from the OASIS-2 Part 1 clinical and MRI pipeline."""

import argparse
import hashlib
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from review import review, verify_exports
from run import execute as prepare_visits
from run_week3 import execute as prepare_images
from src.archives import cache_path
from src.clinical import KEYS
from src.partition import SPLITS
from src.run_files import PROJECT, latest_run, read_json, write_json
from src.week3_verification import image_manifest
from verify_archive import verify

LOG = logging.getLogger("project")


def clinical_run(project: Path, rebuild: bool) -> tuple[Path, bool]:
    outputs = project / "outputs"
    if not rebuild and (outputs / "latest_run.txt").exists():
        run = latest_run(outputs)
        LOG.info("Reusing %s", run.name)
        return run, False

    cache = project / "data/extracted_cache"
    run = prepare_visits(project / "data/input", outputs, cache)
    review(run)
    archive = Path(read_json(run / "status.json")["archive"])
    verify(run, cache_path(archive, cache))
    return run, True


def check_clinical(run: Path) -> dict:
    """Recompute feature and label alignment without modifying the published run."""
    status = read_json(run / "status.json")
    source = read_json(run / "source_integrity.json")
    if not source["gzip_crc_verified"] or read_json(run / "export_checks.json")["result"] != "PASS":
        raise ValueError("The clinical run has not passed source and export checks.")
    with Path(status["clinical_table"]).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source["clinical_sha256"]:
            raise ValueError("The clinical source changed. Check the input and run with --rebuild.")

    week1, week2 = run / "week1", run / "week2"
    clinical = pd.read_csv(week1 / "clinical_inventory.csv")
    paired = pd.read_csv(week1 / "paired_dataset.csv")
    scans = pd.read_csv(week1 / "mri_inventory.csv")
    verified = verify_exports(week2, clinical, paired, scans)
    names = pd.read_csv(week2 / "feature_names.csv").feature.tolist()
    for split in SPLITS:
        if pd.read_csv(week2 / f"X_{split}.csv", nrows=0).columns.tolist() != names:
            raise ValueError(f"Feature names or order changed in {split}.")

    return {
        "clinical_visits": len(clinical),
        "clinical_patients": int(clinical.patient_id.nunique()),
        "paired_visits": len(paired),
        "paired_patients": int(paired.patient_id.nunique()),
        "unpaired_visits": len(clinical) - len(paired),
        "passed_acquisitions": int(scans.qc.eq("PASS").sum()),
        "archive_files_verified": source["files_identical"],
        "features": names,
        "split_seed": read_json(week2 / "verification.json")["split_seed"],
        **verified,
    }


def combine_visits(run: Path, images: Path, clinical: dict) -> tuple[pd.DataFrame, dict]:
    """Attach features in Week 02 matrix order, then match images by identity and source."""
    qc = read_json(images / "reports/verification.json")
    if Path(qc["week2_run"]).resolve() != run.resolve():
        raise ValueError("The MRI and clinical exports belong to different runs.")
    if (
        not qc["week2_assignments_preserved"]
        or any(qc["patient_overlap"].values())
        or qc["cross_partition_identical_images"]
        or qc["augmented_validation_or_test_images"]
    ):
        raise ValueError("MRI split verification failed.")

    week2 = run / "week2"
    features = clinical["features"]
    identity = [*KEYS, "split", "target", "mri_path", "voxel_sha256"]
    parts, totals = [], {}
    for split in SPLITS:
        visits = pd.read_csv(week2 / f"{split}.csv")
        values = np.load(week2 / f"X_{split}.npy", allow_pickle=False)
        labels = np.load(week2 / f"y_{split}.npy", allow_pickle=False)
        np.testing.assert_array_equal(visits.target, labels)
        if values.shape != (len(visits), len(features)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {split} feature matrix.")
        visits["week2_row"] = visits.index
        visits[features] = values
        scans = pd.read_csv(image_manifest(images / "manifests", split))
        if not scans.split.eq(split).all() or not scans.augmented.eq(False).all():
            raise ValueError(f"Misplaced or augmented scan in {split}.")
        # A failed scan can leave a gap in week2_row. Never shift another visit's features up.
        columns = [*identity, "processed_path", "processed_sha256"]
        paired = visits.merge(scans[columns], on=identity, validate="one_to_one", how="inner")
        if len(paired) != len(scans) or len(paired) != qc["partitions"][split]["usable"]:
            raise ValueError(f"An image does not match its Week 02 visit in {split}.")
        totals[split] = {
            "patients": int(paired.patient_id.nunique()),
            "visits": len(paired),
            "class_0": int(paired.target.eq(0).sum()),
            "class_1": int(paired.target.eq(1).sum()),
        }
        parts.append(
            paired[
                [
                    *KEYS,
                    "split",
                    "week2_row",
                    "target",
                    *features,
                    "mri_path",
                    "processed_path",
                    "voxel_sha256",
                    "processed_sha256",
                ]
            ]
        )

    final = pd.concat(parts, ignore_index=True)
    if final.duplicated(KEYS).any() or final.groupby("patient_id").split.nunique().gt(1).any():
        raise ValueError("Duplicate visit or participant in multiple splits.")
    if (
        len(final) != qc["valid_images"]
        or len(final) + qc["failed"] != clinical["rows_verified"]
        or final.patient_id.nunique() != qc["patients"]
    ):
        raise ValueError("Combined visit or participant counts do not reconcile.")
    return final, {
        "dataset": "OASIS-2 Part 1",
        "run": run.name,
        "clinical": clinical,
        "imaging": qc,
        "splits": totals,
        "patients": int(final.patient_id.nunique()),
        "visits": len(final),
        "label": "Same-visit CDR > 0",
    }


def publish(project: Path, run: Path, fresh: bool, table: pd.DataFrame, summary: dict) -> Path:
    from src.project_report import REPORT, build_report

    final = project / "outputs/final"
    final.mkdir(parents=True, exist_ok=True)
    report = project.parent / REPORT
    targets = [final / "multimodal_manifest.csv", final / "verification.json", report]
    if fresh:
        targets.append(project / "outputs/latest_run.txt")
    staged, backups = [], {}
    try:
        for target in targets:
            with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as temp:
                staged.append(Path(temp.name))
        table.to_csv(staged[0], index=False)
        pd.testing.assert_frame_equal(pd.read_csv(staged[0]), table, check_dtype=False)
        write_json(staged[1], summary)
        build_report(staged[2], summary)
        if fresh:
            staged[3].write_text(str(run), encoding="utf-8")

        # Publish the run pointer last. A locked PDF must not leave a new CSV beside an old report.
        for temp, target in zip(staged, targets, strict=True):
            previous = target.read_bytes() if target.exists() else None
            temp.replace(target)
            backups[target] = previous
    except Exception:
        for target, previous in backups.items():
            if previous is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(previous)
        raise
    finally:
        for temp in staged:
            temp.unlink(missing_ok=True)
    return report


def run_pipeline(project: Path = PROJECT, *, rebuild: bool = False) -> tuple[Path, int]:
    project = project.resolve()
    LOG.info("Week 1 | Match clinical visits and structural MRI acquisitions")
    run, fresh = clinical_run(project, rebuild)
    LOG.info("Week 2 | Check patient assignments, clinical features and labels")
    clinical = check_clinical(run)
    LOG.info("Week 3 | Validate cached volumes and normalize missing scans")
    images = project / "outputs/week3"
    previous = images / "reports/verification.json"
    if previous.exists() and "Part 2" in read_json(previous)["source"]:
        # Keep a separately prepared Part 2 dataset intact.
        images = project / "outputs/final/week3"
    excluded = prepare_images(run, images, source="week2")
    table, summary = combine_visits(run, images, clinical)
    report = publish(project, run, fresh, table, summary)
    LOG.info("Combined %d visits from %d patients", len(table), summary["patients"])
    LOG.info("Manifest: %s", project / "outputs/final/multimodal_manifest.csv")
    LOG.info("Report: %s", report)
    return report, excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Create a new Week 1 and 2 run")
    parser.add_argument("--no-open", action="store_true", help="Do not open the PDF")
    args = parser.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / "outputs/.matplotlib"))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    try:
        report, excluded = run_pipeline(rebuild=args.rebuild)
    except Exception as exc:
        LOG.error("Project stopped: %s", exc)
        return 1
    if os.name == "nt" and not args.no_open:
        try:
            os.startfile(report)
        except OSError as exc:
            LOG.warning("Open the report manually (%s).", exc)
    if excluded:
        LOG.warning("%d sessions excluded. Review the Week 3 error log.", excluded)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
