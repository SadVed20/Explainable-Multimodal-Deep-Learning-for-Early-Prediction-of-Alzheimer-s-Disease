"""Reconcile a completed Part 1 run against its inputs and exported matrices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.clinical import KEYS, NUMERIC, clean, read_clinical
from src.mri import SCAN, VOLUME_ERRORS, inspect_volume, pair_files
from src.run_files import latest_run, read_json, write_json

SPLITS = ("train", "validation", "test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_exports(w2, clinical, paired, scans):
    """Reconstruct the training-only transforms without loading a serialized estimator."""
    mapping = (
        pd.read_csv(w2 / "patient_split.csv").set_index("patient_id", verify_integrity=True).split
    )
    require(
        set(mapping.index) == set(clinical.patient_id) and set(mapping) == set(SPLITS),
        "Invalid participant mapping",
    )
    for name, source in [
        ("clinical_all_visits", clinical),
        ("paired_all_visits", paired),
        ("mri_acquisitions", scans.loc[scans.qc.eq("PASS")]),
    ]:
        exported = pd.read_csv(w2 / f"{name}_with_split.csv")
        expected = source.assign(split=source.patient_id.map(mapping))
        pd.testing.assert_frame_equal(exported, expected.reset_index(drop=True), check_dtype=False)
    require(
        scans.assign(split=scans.patient_id.map(mapping))
        .groupby("voxel_sha256")
        .split.nunique()
        .le(1)
        .all(),
        "A voxel hash crosses splits",
    )
    eligible = paired.dropna(subset=["target"])
    train = eligible.loc[eligible.patient_id.map(mapping).eq("train")]
    medians = train[NUMERIC].median()
    indicators = [c for c in NUMERIC if train[c].isna().any()]
    sex_mode = train.sex.mode().iat[0]
    categories = sorted(train.sex.dropna().unique())

    def numeric(df):
        return np.column_stack([df[NUMERIC].fillna(medians), df[indicators].isna()]).astype(float)

    reference = numeric(train)
    mean, std = reference.mean(axis=0), reference.std(axis=0)
    std[std == 0] = 1
    names = (
        [f"numeric__{c}" for c in NUMERIC]
        + [f"numeric__missingindicator_{c}" for c in indicators]
        + [f"categorical__sex_{c}" for c in categories]
    )
    require(
        pd.read_csv(w2 / "feature_names.csv").feature.tolist() == names, "Unexpected feature list"
    )
    for split in SPLITS:
        part = pd.read_csv(w2 / f"{split}.csv")
        rows = eligible.loc[eligible.patient_id.map(mapping).eq(split)].sort_values(
            ["patient_id", "visit_day", "mri_id"]
        )
        pd.testing.assert_frame_equal(
            part, rows.reset_index(drop=True).assign(split=split), check_dtype=False
        )
        sex = part.sex.fillna(sex_mode)
        expected_x = np.column_stack(
            [(numeric(part) - mean) / std] + [sex.eq(c) for c in categories]
        )
        expected_y = part.cdr.gt(0).to_numpy(dtype=np.int64)
        require(set(expected_y) == {0, 1}, f"Missing class in {split}")
        x = np.load(w2 / f"X_{split}.npy", allow_pickle=False)
        y = np.load(w2 / f"y_{split}.npy", allow_pickle=False)
        csv = pd.read_csv(w2 / f"X_{split}.csv")
        require(
            csv.columns.tolist() == names and np.isfinite(x).all(), "Invalid exported predictors"
        )
        np.testing.assert_allclose(x, expected_x, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(csv.to_numpy(), expected_x, rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(y, expected_y)
    return dict(
        rows_verified=len(eligible),
        features_verified=len(names),
        matrix_splits_verified=list(SPLITS),
    )


def audit_raw(scans, w1):
    """List nonstandard RAW files separately. They never enter supervised data."""
    extra = []
    for session, group in scans.groupby("mri_id"):
        files = [Path(p) for p in group.loc[group.acquisition.notna(), "mri_path"]]
        if not files:
            continue
        require(
            all(p.is_file() and p.parent.parent.name.upper() == session for p in files),
            f"Missing or misplaced acquisition in {session}",
        )
        raw = files[0].parent
        standard = {p for p in raw.iterdir() if p.is_file() and SCAN.fullmatch(p.name)}
        require(standard == set(files), f"Inventory mismatch for {session}")
        known = set(standard)
        for p in standard:
            if p.name.lower().endswith((".hdr", ".hdr.gz")):
                try:
                    _, payload = pair_files(p)
                except (OSError, ValueError) as exc:
                    if group.loc[group.mri_path.eq(str(p)), "qc"].eq("PASS").any():
                        raise ValueError(f"Invalid companion for {p}: {exc}") from exc
                else:
                    known.add(payload)
        for p in sorted(f for f in raw.iterdir() if f.is_file() and f not in known):
            reason = "Outside standard RAW MPR file pattern"
            match = ""
            if p.name.lower().endswith((".hdr", ".hdr.gz")):
                try:
                    digest = inspect_volume(p)["voxel_sha256"]
                    match = ", ".join(group.loc[group.voxel_sha256.eq(digest), "acquisition"])
                    if match:
                        reason = "Same voxel data as a standard acquisition in this session"
                except VOLUME_ERRORS as exc:
                    reason = str(exc)
            extra.append([session, p.name, p.stat().st_size, reason, match])
    table = pd.DataFrame(extra, columns=["mri_id", "filename", "bytes", "reason", "same_voxels_as"])
    table.to_csv(w1 / "excluded_raw_files.csv", index=False)
    return len(table)


def review(run: Path) -> dict:
    status = read_json(run / "status.json")
    require(
        all(status[w].startswith("AUTOMATED CHECKS PASSED") for w in ("week1", "week2")),
        "Run must pass both automated stages first",
    )
    w1, w2 = run / "week1", run / "week2"
    clinical = pd.read_csv(w1 / "clinical_inventory.csv")
    paired = pd.read_csv(w1 / "paired_dataset.csv")
    scans = pd.read_csv(w1 / "mri_inventory.csv")
    path = Path(status["clinical_table"])
    source, data = read_clinical([path.parent])
    require(source.resolve() == path, "Clinical input changed")
    original, _, _ = clean(data)
    pd.testing.assert_frame_equal(clinical, original, check_dtype=False)
    valid = scans.loc[scans.qc.eq("PASS")]
    first = valid.sort_values(["acquisition", "mri_path"]).drop_duplicates(KEYS)
    expected = clinical.merge(first, on=KEYS, validate="one_to_one").sort_values(KEYS)
    pd.testing.assert_frame_equal(
        paired.sort_values(KEYS).reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )
    unmatched = pd.read_csv(w1 / "unmatched_records.csv")
    require(
        set(unmatched.mri_id) == set(clinical.mri_id) ^ set(first.mri_id),
        "Mismatch in unpaired visits",
    )
    checks = verify_exports(w2, clinical, paired, scans)
    checks.update(
        raw_files_excluded=audit_raw(scans, w1),
        clinical_rows_verified=len(clinical),
        mri_only_sessions=int(unmatched._merge.eq("right_only").sum()),
        missing_mri_visits=int(unmatched._merge.eq("left_only").sum()),
    )

    review_rows = []
    paired_ids = set(paired.patient_id)
    for subject, visits in clinical.sort_values("visit_day").groupby("patient_id"):
        if "group" not in visits:
            continue
        cdr = visits.cdr.dropna()
        if len(cdr) < 2:
            continue
        group = visits.group.iloc[0]
        pattern = (
            "Converted"
            if cdr.iloc[0] == 0 and cdr.max() > 0
            else "Nondemented"
            if cdr.max() == 0
            else "Demented"
            if cdr.min() > 0
            else "Mixed"
        )
        if pd.notna(group) and (group != pattern or visits.group.nunique() > 1):
            review_rows.append([subject, subject in paired_ids, group, " / ".join(map(str, cdr))])
    flags = pd.DataFrame(
        review_rows, columns=["patient_id", "in_paired_subset", "source_group", "cdr_in_time_order"]
    )
    flags.to_csv(w1 / "group_review.csv", index=False)
    counts = valid.groupby("mri_id").size()
    unusual = counts[~counts.isin([3, 4])]
    unusual.rename("standard_acquisitions").to_csv(w1 / "acquisition_count_review.csv")
    checks.update(
        group_review_all=len(flags),
        group_review_paired=int(flags.in_paired_subset.sum()),
        unusual_acquisition_counts=len(unusual),
        result="PASS",
    )
    write_json(run / "export_checks.json", checks)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = args.run or latest_run()
    print(review(run))
