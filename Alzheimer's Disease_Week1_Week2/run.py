"""Prepare OASIS-2 Part 1, verify the exports and publish the latest report."""

import argparse
import os
import traceback
from datetime import datetime
from pathlib import Path

from review import review
from scan_review import generate as generate_scan_review
from src.archives import cache_path, prepare
from src.clinical import clean, read_clinical
from src.linkage import match_visits, scan_inventory, summarize_coverage
from src.partition import export_partitions
from src.run_files import (
    OUTPUTS,
    RUN_FORMAT,
    read_json,
    write_coverage_notes,
    write_json,
    write_partition_notes,
)
from src.run_files import PROJECT as BASE
from verify_archive import verify


def resolve_archive(input_dir: Path, archive_path: Path | None = None) -> Path:
    """Resolve exactly one Part 1 archive without scanning unrelated downloads."""
    archives = [
        p
        for p in input_dir.rglob("*")
        if p.is_file()
        and p.name.lower().endswith((".tar.gz", ".tgz", ".tar", ".zip", ".rar", ".7z"))
    ]
    pointer = input_dir / "archive_path.txt"
    if archive_path is None and pointer.is_file():
        archive_path = input_dir / pointer.read_text(encoding="utf-8-sig").strip()
    if archive_path is not None:
        archives.append(archive_path)
    paths = {p.resolve() for p in archives}
    if len(paths) != 1 or next(iter(paths)).name.lower() != "oas2_raw_part1.tar.gz":
        raise ValueError(
            "Provide exactly one OAS2_RAW_PART1.tar.gz in the input folder or via --archive. "
            "Remove other archives from the input folder."
        )
    path = paths.pop()
    if not path.is_file():
        raise FileNotFoundError(
            f"Part 1 archive not found at {path}. Check --archive or archive_path.txt."
        )
    if any(p.is_dir() and p.name.upper().startswith("OAS2_") for p in input_dir.rglob("*")):
        raise ValueError("Keep extracted MRI folders outside the input directory.")
    return path


def execute(
    input_dir: Path,
    output_dir: Path,
    cache: Path,
    synthetic: bool = False,
    archive_path: Path | None = None,
) -> Path:
    """Create a private run without changing the published run pointer."""
    run = output_dir / datetime.now().strftime(RUN_FORMAT)
    week1, week2 = run / "week1", run / "week2"
    week1.mkdir(parents=True)
    week2.mkdir()
    status = {
        "dataset_mode": "SYNTHETIC TEST ONLY"
        if synthetic
        else "USER-SUPPLIED DATA (provenance requires user verification)",
        "dataset_scope": "PART 1 ONLY; partial OASIS-2 coverage expected",
        "week1": "NOT COMPLETED",
        "week2": "NOT COMPLETED",
    }
    print(f"Run folder: {run}", flush=True)
    try:
        archive = resolve_archive(input_dir, archive_path)
        source, raw = read_clinical([input_dir])
        status.update(
            archive=str(archive),
            archive_bytes=archive.stat().st_size,
            clinical_table=str(source.resolve()),
        )
        write_json(run / "status.json", status)

        print("Week 1 | Matching clinical visits to MRI sessions", flush=True)
        raw.to_csv(week1 / "clinical_source_inventory.csv", index=False)
        clinical, rejected, audit = clean(raw)
        clinical.to_csv(week1 / "clinical_inventory.csv", index=False)
        rejected.to_csv(week1 / "rejected_clinical_records.csv", index=False)
        audit.to_csv(week2 / "cleaning_audit.csv", index=False)
        if clinical.empty:
            raise ValueError("No valid clinical identifiers. See rejected_clinical_records.csv.")

        scans = scan_inventory(prepare(input_dir, cache, archive), week1)
        passed = scans.loc[scans.qc.eq("PASS")]
        paired = match_visits(clinical, passed, week1)
        counts = summarize_coverage(len(raw), clinical, scans, paired, week1)
        write_coverage_notes(week1, status, counts)
        status["week1"] = "AUTOMATED CHECKS PASSED - Part 1 subset"
        status["manual_review_required"] = (
            "Confirm data permissions and clinical provenance. Review rejected records, "
            "unmatched visits and full MRI volumes before training."
        )
        write_json(run / "status.json", status)
        print(
            f"Matched {len(paired)} visits for {counts['paired_patients']} participants.",
            flush=True,
        )

        print("Week 2 | Splitting participants and fitting clinical transforms", flush=True)
        checks = export_partitions(clinical, paired, passed, week2)
        write_partition_notes(week2, status, checks)
        status["week2"] = "AUTOMATED CHECKS PASSED"
        write_json(run / "status.json", status)
        return run
    except Exception as exc:
        status["error"] = str(exc)
        write_json(run / "status.json", status)
        (run / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def run_project(
    input_dir: Path, output_dir: Path, cache: Path, archive_path: Path | None = None
) -> Path:
    """Publish only after the independent checks and scan viewer have finished."""
    from make_report import publish

    run = execute(input_dir, output_dir, cache, archive_path=archive_path)
    status = read_json(run / "status.json")
    try:
        print("Checking clinical exports and MRI assignments...", flush=True)
        review(run)
        print("Comparing extracted files with the source archive...", flush=True)
        verify(run, cache_path(Path(status["archive"]), cache))
        print("Creating the private scan viewer...", flush=True)
        generate_scan_review(run)
        return publish(run)
    except Exception as exc:
        status["error"] = str(exc)
        write_json(run / "status.json", status)
        (run / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "data/input")
    parser.add_argument("--archive", type=Path, help="Path to an external OAS2_RAW_PART1.tar.gz")
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    parser.add_argument("--cache", type=Path, default=BASE / "data/extracted_cache")
    parser.add_argument("--no-open", action="store_true", help="Skip opening the PDF on Windows")
    args = parser.parse_args()
    try:
        report = run_project(
            args.input.resolve(), args.output.resolve(), args.cache.resolve(), args.archive
        )
    except Exception as exc:
        print(f"Run failed: {exc}", flush=True)
        return 1
    if os.name == "nt" and not args.no_open:
        try:
            os.startfile(report)
        except OSError as exc:
            print(f"Could not launch the PDF application ({exc}). Open {report} manually.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
