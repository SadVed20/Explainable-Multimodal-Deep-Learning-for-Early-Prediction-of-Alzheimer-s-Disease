"""Verify and publish the OASIS-2 PDF while preserving the last successful run."""

import argparse
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

from src.report_pages import REPORT, TITLE, build
from src.run_files import (
    OUTPUTS,
    PROJECT,
    RUN_FORMAT,
    WEEK1_TITLE,
    WEEK2_TITLE,
    latest_run,
    read_json,
)


def validate_pdf(path: Path) -> None:
    """Reopen the finished PDF before replacing the previous report."""
    with path.open("rb") as stream:
        pdf = PdfReader(stream, strict=True)
        headings = ("MRI and clinical coverage", "Training data and verification")
        if (
            not pdf.metadata
            or pdf.metadata.title != TITLE
            or len(pdf.pages) != 2
            or any(
                title not in page.extract_text()
                for title, page in zip(headings, pdf.pages, strict=True)
            )
        ):
            raise ValueError(f"Incomplete or unrecognized report: {path}")


def remove_old_reports(run: Path) -> None:
    """Remove only the generated reports of earlier runs. Preserve all other artifacts."""
    outputs = run.parent.resolve()
    for old in outputs.glob("run_*"):
        try:
            stamp = datetime.strptime(old.name, RUN_FORMAT)
        except ValueError:
            continue
        if stamp.strftime(RUN_FORMAT) != old.name or old.name >= run.name:
            continue
        try:
            if old.resolve() != old or not old.is_dir():
                continue
            status = read_json(old / "status.json")
            if not isinstance(status, dict) or not str(status.get("dataset_scope")).startswith(
                "PART 1 ONLY"
            ):
                continue
        except (OSError, ValueError):
            continue
        for relative, heading in [
            (REPORT, None),
            ("week1/WEEK1_REPORT.md", WEEK1_TITLE),
            ("week2/WEEK2_REPORT.md", WEEK2_TITLE),
        ]:
            candidate = old / relative
            try:
                if not candidate.is_file() or candidate.resolve() != candidate:
                    continue
                if heading:
                    with candidate.open(encoding="utf-8") as file:
                        if file.readline().strip() != heading:
                            continue
                else:
                    validate_pdf(candidate)
                candidate.unlink()
                print(f"Removed earlier report: {old.name}/{relative}")
            except (OSError, PdfReadError, ValueError) as exc:
                print(f"Warning: kept {candidate} ({exc}).")


def publish(run: Path, preview: bool = False) -> Path:
    """Stage, check and replace the PDF, then retire previous report files."""
    run = run.resolve()
    outputs = run.parent
    target = (PROJECT.parent if outputs == OUTPUTS else outputs) / REPORT
    latest = outputs / "latest_run.txt"
    with NamedTemporaryFile(dir=target.parent, suffix=".pdf.tmp", delete=False) as temp:
        staged = Path(temp.name)
    pointer = run / (staged.name + ".txt")
    try:
        build(run, preview=preview, output=staged)
        validate_pdf(staged)
        if latest.exists():
            current = Path(latest.read_text(encoding="utf-8").strip())
            if current.parent == outputs and current.name > run.name and current.is_dir():
                raise ValueError("A newer run is already current. Keeping its report.")
        pointer.write_text(str(run), encoding="utf-8")
        previous = target.read_bytes() if target.is_file() else None
        os.replace(staged, target)
        try:
            os.replace(pointer, latest)
        except OSError:
            # A locked pointer must not leave the PDF and the private run out of sync.
            if previous is None:
                target.unlink()
            else:
                staged.write_bytes(previous)
                os.replace(staged, target)
            raise
    finally:
        staged.unlink(missing_ok=True)
        pointer.unlink(missing_ok=True)
    print(f"Updated report: {target}", flush=True)
    remove_old_reports(run)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    run = args.run or latest_run()
    publish(run, args.preview)
