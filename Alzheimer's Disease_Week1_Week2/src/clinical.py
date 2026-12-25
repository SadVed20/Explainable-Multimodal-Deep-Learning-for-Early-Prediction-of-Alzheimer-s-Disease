"""Clinical inventory, conservative cleaning, and longitudinal coverage."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["patient_id", "mri_id"]
ALIASES = {
    "subjectid": "patient_id",
    "patientid": "patient_id",
    "mriid": "mri_id",
    "mrid": "mri_id",
    "visit": "visit",
    "mrdelay": "visit_day",
    "group": "group",
    "mf": "sex",
    "sex": "sex",
    "gender": "sex",
    "hand": "hand",
    "handedness": "hand",
    "age": "age",
    "educ": "education",
    "education": "education",
    "ses": "ses",
    "mmse": "mmse",
    "cdr": "cdr",
    "etiv": "etiv",
    "nwbv": "nwbv",
    "asf": "asf",
}
NUMERIC = ["age", "education", "ses", "mmse"]
CATEGORICAL = ["sex"]
FEATURES = NUMERIC + CATEGORICAL
RANGES = {
    "age": (60, 110),
    "education": (0, 30),
    "ses": (1, 5),
    "mmse": (0, 30),
    "cdr": (0, 3),
    "visit": (1, 100),
    "visit_day": (0, 36525),
    "etiv": (0, 10000),
    "nwbv": (0, 1),
    "asf": (0, 10),
}


REQUIRED = {*KEYS, "cdr", "visit_day", "visit"}
MRI_ID = r"OAS2_\d+_MR\d+"


def read_clinical(roots: list[Path]) -> tuple[Path, pd.DataFrame]:
    """Require one longitudinal sheet with unambiguous column names."""
    candidates = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            suffix = path.suffix.lower()
            if suffix not in {".csv", ".xls", ".xlsx"} or not path.is_file():
                continue
            try:
                if suffix == ".csv":
                    tables = [pd.read_csv(path, dtype=str, encoding="utf-8-sig")]
                else:
                    tables = pd.read_excel(path, sheet_name=None, dtype=str).values()
            except (ValueError, UnicodeError, ImportError) as exc:
                raise ValueError(f"Cannot read clinical input {path.name}: {exc}") from exc

            for table in tables:
                table = table.rename(columns=normalize_column)
                if not REQUIRED.issubset(table.columns):
                    continue
                duplicates = table.columns[table.columns.duplicated()]
                if len(duplicates):
                    raise ValueError(
                        f"Duplicate clinical columns in {path.name}: {duplicates.tolist()}"
                    )
                ids = table["mri_id"].astype("string").str.strip().str.upper()
                if ids.str.fullmatch(MRI_ID).any():
                    candidates.append((path, table))

    if not candidates:
        raise ValueError(
            "No OASIS-2 clinical table found. Supply a longitudinal CSV, XLS or XLSX file."
        )
    if len(candidates) != 1:
        names = ", ".join(path.name for path, _ in candidates)
        raise ValueError(
            f"Multiple clinical tables found. Keep a single longitudinal sheet: {names}"
        )
    source, table = candidates[0]
    missing = set(FEATURES) - set(table.columns)
    if missing:
        raise ValueError(f"Clinical table missing required features: {sorted(missing)}")
    print(f"Clinical table: {source}", flush=True)
    return source, table


def normalize_column(column: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", str(column).lower())
    return ALIASES.get(key, str(column))


def validate_numeric(raw: pd.Series, column: str) -> pd.Series:
    low, high = RANGES[column]
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    valid = values.between(low, high)
    if column == "cdr":
        valid &= values.isin([0, 0.5, 1, 2, 3])
    if column in ("visit", "visit_day", "ses", "mmse"):
        valid &= values.mod(1).eq(0)
    if column in ("etiv", "nwbv", "asf"):
        valid &= values.gt(0)
    return values.where(valid)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return accepted visits, rejected rows with reasons, and the cleaning audit."""
    df = df.copy()
    df["source_row"] = np.arange(len(df)) + 2
    for k in KEYS:
        df[k] = df[k].astype("string").str.strip().str.upper()
    valid = (
        df.patient_id.str.fullmatch(r"OAS2_\d+").fillna(False)
        & df.mri_id.str.fullmatch(MRI_ID).fillna(False)
        & (df.mri_id.str.replace(r"_MR\d+$", "", regex=True) == df.patient_id).fillna(False)
    )
    rejected = df.loc[~valid].assign(reason="Invalid or inconsistent subject/session ID")
    df = df.loc[valid].copy()
    exact = df.drop(columns="source_row").duplicated()
    rejected = pd.concat(
        [rejected, df.loc[exact].assign(reason="Exact duplicate clinical row")], ignore_index=True
    )
    df = df.loc[~exact].copy()
    conflicts = df.duplicated(KEYS, keep=False)
    rejected = pd.concat(
        [rejected, df.loc[conflicts].assign(reason="Conflicting duplicate session records")],
        ignore_index=True,
    )
    df = df.loc[~conflicts].copy()
    audit = []
    for c, (lo, hi) in RANGES.items():
        if c not in df:
            continue
        raw = df[c].copy()
        df[c] = validate_numeric(raw, c)
        audit.append(
            {
                "variable": c,
                "source_missing": int(raw.isna().sum()),
                "invalid_to_missing": int((raw.notna() & df[c].isna()).sum()),
                "unit_or_rule": f"{lo} to {hi}; source units retained",
            }
        )
    for c, mapping in [
        ("sex", {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}),
        ("hand", {"R": "R", "RIGHT": "R", "L": "L", "LEFT": "L"}),
    ]:
        if c not in df:
            continue
        raw = df[c].copy()
        df[c] = raw.astype("string").str.strip().str.upper().map(mapping)
        audit.append(
            {
                "variable": c,
                "source_missing": int(raw.isna().sum()),
                "invalid_to_missing": int((raw.notna() & df[c].isna()).sum()),
                "unit_or_rule": str(mapping),
            }
        )
    if "group" in df:
        df["group"] = (
            df["group"]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(
                {
                    "nondemented": "Nondemented",
                    "non-demented": "Nondemented",
                    "demented": "Demented",
                    "converted": "Converted",
                }
            )
        )
    # A missed scan can shift the visit number even when both IDs match.
    df["session_number"] = pd.to_numeric(df.mri_id.str.extract(r"_MR(\d+)$")[0])
    df["visit_number_differs"] = df.visit.notna() & df.visit.ne(df.session_number)
    df["stage"] = df.cdr.map(
        {
            0: "No dementia",
            0.5: "Very mild impairment",
            1: "Mild dementia",
            2: "Moderate dementia",
            3: "Severe dementia",
        }
    )
    df["target"] = df.cdr.map(lambda x: int(x > 0) if pd.notna(x) else np.nan)
    df = df.sort_values(["patient_id", "visit_day", "mri_id"]).reset_index(drop=True)
    return df, rejected, pd.DataFrame(audit)


def trajectories(clinical: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """Measure observed follow-up without treating missing visits as negative labels."""
    rows = []
    paired_ids = set(paired.mri_id)
    for patient, group in clinical.groupby("patient_id"):
        timed = group.dropna(subset=["visit_day"]).sort_values("visit_day")
        labeled = timed.dropna(subset=["target"])
        paired_visits = timed[timed.mri_id.isin(paired_ids)]
        duplicate_days = timed.visit_day.duplicated().any()
        baseline = labeled.iloc[0] if len(labeled) else None
        later = labeled[labeled.visit_day > baseline.visit_day] if baseline is not None else labeled
        baseline_zero = (
            baseline is not None
            and baseline.target == 0
            and baseline.visit_day == 0
            and not duplicate_days
        )
        future = later[later.target == 1] if baseline_zero else later.iloc[:0]
        outcome = "not eligible"
        if baseline_zero and len(later):
            outcome = (
                "observed conversion"
                if len(future)
                else "no conversion observed (censoring possible)"
            )
        rows.append(
            {
                "patient_id": patient,
                "clinical_visits": len(group),
                "dated_visits": timed.visit_day.nunique(),
                "paired_dated_visits": paired_visits.visit_day.nunique(),
                "labeled_dated_visits": labeled.visit_day.nunique(),
                "followup_days": float(timed.visit_day.max() - timed.visit_day.min())
                if len(timed)
                else None,
                "duplicate_visit_days": bool(duplicate_days),
                "baseline_mri_id": baseline.mri_id if baseline is not None else None,
                "baseline_paired": bool(baseline is not None and baseline.mri_id in paired_ids),
                "baseline_zero": bool(baseline_zero),
                "outcome_observed": outcome,
                "first_positive_visit_day": float(future.visit_day.min()) if len(future) else None,
            }
        )
    return pd.DataFrame(rows)
