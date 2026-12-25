"""Match raw MRI acquisitions to clinical visits and measure coverage."""

from pathlib import Path

import pandas as pd

from .clinical import KEYS, trajectories
from .mri import inventory


def scan_inventory(roots: list[Path], out: Path) -> pd.DataFrame:
    scans = pd.DataFrame(inventory(roots))
    if scans.empty:
        raise ValueError("No OAS2_####_MR# folders found. Check the extracted archive.")
    scans.to_csv(out / "mri_inventory.csv", index=False)
    scans.loc[scans.qc.eq("FAIL")].to_csv(out / "mri_errors.csv", index=False)
    if not scans.qc.eq("PASS").any():
        raise ValueError("No MRI acquisitions passed technical checks. See mri_errors.csv.")
    return scans


def match_visits(clinical: pd.DataFrame, passed: pd.DataFrame, out: Path) -> pd.DataFrame:
    duplicates = passed.loc[passed.voxel_sha256.duplicated(keep=False)]
    duplicates.to_csv(out / "duplicate_voxels.csv", index=False)
    if duplicates.groupby("voxel_sha256").patient_id.nunique().gt(1).any():
        raise ValueError("Identical voxels belong to different patients. See duplicate_voxels.csv.")

    selected = passed.sort_values(["acquisition", "mri_path"]).drop_duplicates(KEYS)
    visits = clinical.merge(selected, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    matched = visits["_merge"].eq("both")
    visits.loc[~matched].to_csv(out / "unmatched_records.csv", index=False)
    paired = visits.loc[matched].drop(columns="_merge")
    paired.to_csv(out / "paired_dataset.csv", index=False)
    if paired.empty:
        raise ValueError("No matched visits. Check the MRI IDs and the clinical table.")
    return paired


def summarize_coverage(
    source_rows: int, clinical: pd.DataFrame, scans: pd.DataFrame, paired: pd.DataFrame, out: Path
) -> dict:
    followup = trajectories(clinical, paired)
    followup.to_csv(out / "longitudinal_coverage.csv", index=False)
    baseline = (
        followup.baseline_zero & followup.baseline_paired & followup.labeled_dated_visits.ge(2)
    )
    patients = clinical.patient_id.nunique()
    paired_patients = paired.patient_id.nunique()
    counts = {
        "clinical_source_rows": source_rows,
        "clinical_accepted_visits": len(clinical),
        "clinical_patients": patients,
        "mri_sessions_found": scans.mri_id.nunique(),
        "mri_patients_found": scans.patient_id.nunique(),
        "mri_acquisitions_passed": int(scans.qc.eq("PASS").sum()),
        "mri_entries_failed": int(scans.qc.eq("FAIL").sum()),
        "paired_patients": paired_patients,
        "paired_visits": len(paired),
        "clinical_patients_without_paired_mri": patients - paired_patients,
        "clinical_visits_without_paired_mri": len(clinical) - len(paired),
        "paired_patient_percent_of_clinical": round(100 * paired_patients / patients, 2),
        "paired_visit_percent_of_clinical": round(100 * len(paired) / len(clinical), 2),
        "clinical_longitudinal_patients": int(followup.dated_visits.ge(2).sum()),
        "paired_longitudinal_patients": int(followup.paired_dated_visits.ge(2).sum()),
        "paired_labeled_visits": int(paired.target.notna().sum()),
        "paired_missing_relative_time": int(paired.visit_day.isna().sum()),
        "baseline_zero_with_paired_mri_and_followup": int(baseline.sum()),
        "observed_converters_with_paired_baseline": int(
            (baseline & followup.outcome_observed.eq("observed conversion")).sum()
        ),
    }
    pd.DataFrame([counts]).to_csv(out / "coverage_report.csv", index=False)
    stages = paired.groupby("stage", dropna=False).agg(
        visits=("mri_id", "size"), patients=("patient_id", "nunique")
    )
    stages.to_csv(out / "stage_distribution.csv")
    return counts
