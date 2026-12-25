"""Participant-level splitting and training-only clinical preprocessing."""

from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .clinical import CATEGORICAL, FEATURES, NUMERIC
from .run_files import write_json

SEED = 42
SPLITS = ("train", "validation", "test")
RATIOS = (0.70, 0.15, 0.15)


def split_patients(eligible: pd.DataFrame) -> dict[str, str]:
    """Choose the seeded split closest to the target visit ratios in both classes."""
    counts = eligible.groupby(["patient_id", "target"]).size().unstack(fill_value=0)
    if len(counts) < 7 or set(counts.columns) != {0, 1}:
        raise ValueError("Insufficient labeled participants or classes for three splits.")

    patients = counts.index
    visits = counts.to_numpy()
    available = (
        eligible[FEATURES].notna().groupby(eligible.patient_id).any().loc[patients].to_numpy()
    )
    target = np.array(RATIOS)[:, None]
    train_candidates = GroupShuffleSplit(n_splits=128, test_size=0.30, random_state=SEED)
    holdout_candidates = GroupShuffleSplit(n_splits=8, test_size=0.5, random_state=SEED)

    best_score = np.inf
    best = None
    for train, holdout in train_candidates.split(patients, groups=patients):
        if not available[train].any(axis=0).all():
            continue
        held_ids = patients[holdout]
        for validation, test in holdout_candidates.split(held_ids, groups=held_ids):
            parts = (train, holdout[validation], holdout[test])
            totals = np.array([visits[part].sum(axis=0) for part in parts])
            if (totals == 0).any():
                continue
            score = np.abs(totals / totals.sum(axis=0) - target).sum()
            if score < best_score:
                best_score, best = score, parts

    if best is None:
        raise ValueError("No split has both classes in each set and usable training features.")
    return {
        patient: name
        for name, indices in zip(SPLITS, best, strict=True)
        for patient in patients[indices]
    }


def model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Use NumPy missing values for compatibility with scikit-learn imputers."""
    data = frame[FEATURES]
    return data.astype(object).where(data.notna(), np.nan)


def fit_preprocessor(train: pd.DataFrame, out: Path) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            ("categorical", categorical, CATEGORICAL),
        ]
    )
    transformer.fit(model_inputs(train))
    fitted = transformer.named_transformers_
    medians = fitted["numeric"].named_steps["imputer"].statistics_
    modes = fitted["categorical"].named_steps["imputer"].statistics_
    np.testing.assert_allclose(medians, train[NUMERIC].median().to_numpy(dtype=float))
    for column, value in zip(CATEGORICAL, modes, strict=True):
        if value not in train[column].mode().tolist():
            raise ValueError(f"Training mode mismatch for {column}.")

    joblib.dump(transformer, out / "clinical_preprocessor.joblib")
    stats = pd.DataFrame({"feature": FEATURES, "training_impute_value": [*medians, *modes]})
    stats.to_csv(out / "training_imputer_statistics.csv", index=False)
    pd.DataFrame({"feature": transformer.get_feature_names_out()}).to_csv(
        out / "feature_names.csv", index=False
    )
    return transformer


def export_split(name: str, part: pd.DataFrame, transformer: ColumnTransformer, out: Path) -> dict:
    part = part.sort_values(["patient_id", "visit_day", "mri_id"]).reset_index(drop=True)
    x = transformer.transform(model_inputs(part))
    y = part.target.to_numpy(dtype=np.int64)
    if not np.isfinite(x).all() or len(x) != len(y) or set(y) != {0, 1}:
        raise ValueError(f"Invalid features or labels in {name}.")
    part.to_csv(out / f"{name}.csv", index=False)
    np.save(out / f"X_{name}.npy", x.astype(np.float32))
    np.save(out / f"y_{name}.npy", y)
    pd.DataFrame(x, columns=transformer.get_feature_names_out()).to_csv(
        out / f"X_{name}.csv", index=False
    )
    return {
        "paired_labeled_patients": part.patient_id.nunique(),
        "paired_labeled_visits": len(part),
        "class_0": int((y == 0).sum()),
        "class_1": int((y == 1).sum()),
    }


def check_voxel_splits(scans: pd.DataFrame) -> None:
    if scans.groupby("voxel_sha256").split.nunique().gt(1).any():
        raise ValueError("An identical MRI volume appears in multiple splits.")


def partition(clinical: pd.DataFrame, paired: pd.DataFrame, out: Path):
    eligible = paired.dropna(subset=["target"]).copy()
    eligible["target"] = eligible.target.astype(int)
    mapping = split_patients(eligible)

    # Assign participants without labeled pairs after the supervised split is fixed.
    remaining = sorted(set(clinical.patient_id) - mapping.keys())
    rng = np.random.default_rng(SEED)
    assignments = rng.choice(SPLITS, size=len(remaining), p=RATIOS)
    mapping.update((pid, str(name)) for pid, name in zip(remaining, assignments, strict=True))

    master = clinical.assign(split=clinical.patient_id.map(mapping))
    linked = paired.assign(split=paired.patient_id.map(mapping))
    eligible["split"] = eligible.patient_id.map(mapping)
    ids = {name: set(master.loc[master.split.eq(name), "patient_id"]) for name in SPLITS}
    overlap = {f"{a}_vs_{b}": len(ids[a] & ids[b]) for a, b in combinations(SPLITS, 2)}
    if (
        any(overlap.values())
        or set(mapping) != set(clinical.patient_id)
        or master.split.isna().any()
    ):
        raise ValueError("The split must assign each participant exactly once.")
    check_voxel_splits(linked)

    master.to_csv(out / "clinical_all_visits_with_split.csv", index=False)
    pd.DataFrame(sorted(mapping.items()), columns=["patient_id", "split"]).to_csv(
        out / "patient_split.csv", index=False
    )
    linked.to_csv(out / "paired_all_visits_with_split.csv", index=False)
    transformer = fit_preprocessor(eligible.loc[eligible.split.eq("train")], out)
    summary, missing = [], []
    for name in SPLITS:
        part = eligible.loc[eligible.split.eq(name)]
        summary.append(
            {
                "split": name,
                "all_patients": len(ids[name]),
                "all_clinical_visits": int(master.split.eq(name).sum()),
                **export_split(name, part, transformer, out),
            }
        )
        for feature in FEATURES:
            missing.append(
                {
                    "split": name,
                    "feature": feature,
                    "missing_before": int(part[feature].isna().sum()),
                }
            )
    pd.DataFrame(summary).to_csv(out / "split_summary.csv", index=False)
    pd.DataFrame(missing).to_csv(out / "missing_by_split.csv", index=False)
    return mapping, summary, overlap


def export_partitions(
    clinical: pd.DataFrame, paired: pd.DataFrame, passed: pd.DataFrame, out: Path
) -> dict:
    mapping, summary, overlap = partition(clinical, paired, out)
    scans = passed.assign(split=passed.patient_id.map(mapping))
    check_voxel_splits(scans)
    scans.to_csv(out / "mri_acquisitions_with_split.csv", index=False)
    checks = {
        "patient_overlap": overlap,
        "all_clinical_patients_assigned": True,
        "all_visits_same_patient_split": True,
        "exact_voxel_duplicate_cross_split": False,
        "imputer_statistics_verified_against_training": True,
        "features": FEATURES,
        "target": "CDR > 0 (CDR=0 is negative; missing CDR excluded)",
        "split_seed": SEED,
        "split_ratio": "approximately 70/15/15 by paired labeled patient; remaining clinical patients assigned separately",
        "partitions": summary,
    }
    write_json(out / "verification.json", checks)
    return checks
