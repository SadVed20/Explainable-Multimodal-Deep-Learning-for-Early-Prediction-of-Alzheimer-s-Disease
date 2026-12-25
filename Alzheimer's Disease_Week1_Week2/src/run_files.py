"""Shared paths and summaries for the OASIS-2 pipeline."""

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT / "outputs"
RUN_FORMAT = "run_%Y%m%d_%H%M%S_%f"
WEEK1_TITLE = "# Week 01 - Dataset inventory and linkage"
WEEK2_TITLE = "# Week 02 - Cleaning and patient-disjoint preprocessing"


def latest_run(outputs: Path = OUTPUTS) -> Path:
    pointer = outputs / "latest_run.txt"
    if not pointer.is_file():
        raise FileNotFoundError(f"No published run in {outputs}. Run run.py first.")
    path = Path(pointer.read_text(encoding="utf-8").strip())
    if not path.is_absolute() or not path.is_dir():
        raise FileNotFoundError(f"The run listed in {pointer} is missing. Run run.py again.")
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_coverage_notes(folder: Path, status: dict, counts: dict) -> None:
    metrics = "\n".join(f"- {key} = {value}" for key, value in counts.items())
    text = f"""{WEEK1_TITLE}

{status["dataset_mode"]}

This run uses the Part 1 archive and `{status["clinical_table"]}`.
Visits match on participant and MRI session IDs. When several acquisitions pass,
the first by filename represents that session.

## Coverage

{metrics}

See `unmatched_records.csv` for visits without a match. Part 1 covers a subset of
the longitudinal cohort.

## Interpretation

The label compares CDR = 0 with CDR > 0 at the same visit. The longitudinal
group stays out of the predictors. Follow-up uses relative visit days.
Review the recorded follow-up intervals before interpreting changes in CDR.
"""
    (folder / "WEEK1_REPORT.md").write_text(text, encoding="utf-8")


def write_partition_notes(folder: Path, status: dict, checks: dict) -> None:
    text = f"""{WEEK2_TITLE}

{status["dataset_mode"]}

The split uses seed {checks["split_seed"]}. All visits for each participant share
one split. The matrices include paired visits with a recorded CDR.

## Clinical features

The model inputs are {", ".join(checks["features"])}. The preprocessor learns
imputation, scaling and one-hot encoding from the training rows. See
`cleaning_audit.csv` and `training_imputer_statistics.csv` for the rules and values.

## Verification

No participant or identical voxel array crosses splits. Inspect the scans and
review the flags before training. A comparison with and without MMSE can help
measure how much the results depend on that assessment.
"""
    (folder / "WEEK2_REPORT.md").write_text(text, encoding="utf-8")
