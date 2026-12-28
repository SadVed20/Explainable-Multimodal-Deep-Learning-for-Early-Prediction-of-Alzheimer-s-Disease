"""Exercise all three stages with a small local archive and no patient data."""

import tarfile
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from PyPDF2 import PdfReader

from run_project import check_clinical, combine_visits, prepare_images, run_pipeline
from src.run_files import latest_run, read_json


def make_inputs(project):
    inputs = project / "data/input"
    inputs.mkdir(parents=True)
    raw = project / "fixture"
    rng = np.random.default_rng(42)
    visits = []
    for i in range(24):
        patient_id = f"OAS2_{i:04d}"
        for visit in range(1, 3 if i == 0 else 2):
            mid = f"{patient_id}_MR{visit}"
            visits.append(
                {
                    "Subject ID": patient_id,
                    "MRI ID": mid,
                    "Visit": visit,
                    "MR Delay": 200 * (visit - 1),
                    "CDR": 0.5 if i % 2 else 0,
                    "Age": 65 + i,
                    "M/F": "F" if i % 3 else "M",
                    "EDUC": 12 + i % 5,
                    "SES": 2 + i % 3,
                    "MMSE": 29 - i % 7,
                    "Group": "Demented" if i % 2 else "Nondemented",
                }
            )
            if i == 23:
                continue
            folder = raw / mid / "RAW"
            folder.mkdir(parents=True)
            image = nib.Nifti1Pair(rng.normal(size=(12, 10, 8)).astype("f4"), np.eye(4))
            image.header.set_xyzt_units("mm")
            nib.save(image, folder / "mpr-1.nifti.hdr")
    pd.DataFrame(visits).to_csv(inputs / "oasis_longitudinal.csv", index=False)
    with tarfile.open(inputs / "OAS2_RAW_PART1.tar.gz", "w:gz") as archive:
        archive.add(raw, arcname="OAS2_RAW_PART1")


class ProjectTests(unittest.TestCase):
    def test_fresh_run_reuse_and_mismatched_session(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            make_inputs(project)
            outputs = project / "outputs"
            final = outputs / "final"
            with patch("run_project.prepare_images", partial(prepare_images, shape=(12, 12, 12))):
                report, excluded = run_pipeline(project)
                self.assertEqual(excluded, 0)
                self.assertEqual(len(PdfReader(str(report)).pages), 2)
                run = latest_run(outputs)
                matrix = pd.read_csv(final / "multimodal_manifest.csv")
                self.assertEqual((len(matrix), matrix.patient_id.nunique()), (24, 23))
                self.assertTrue(matrix.groupby("patient_id").split.nunique().eq(1).all())
                self.assertTrue(all(Path(p).is_file() for p in matrix.processed_path))
                clinical = check_clinical(run)
                self.assertEqual(clinical["unpaired_visits"], 1)
                for split, rows in matrix.groupby("split"):
                    values = np.load(run / f"week2/X_{split}.npy")
                    np.testing.assert_allclose(rows[clinical["features"]], values[rows.week2_row])
                with patch(
                    "run_project.prepare_visits", side_effect=AssertionError("repeated Week 1")
                ):
                    run_pipeline(project)
                self.assertEqual(latest_run(outputs), run)
                checks = read_json(final / "verification.json")
                self.assertEqual(checks["imaging"]["statuses"], {"REUSED": 24})

            images = outputs / "week3"
            train = images / "manifests/train_image_manifest.csv"
            records = pd.read_csv(train)
            records.loc[0, "target"] = 1 - records.loc[0, "target"]
            records.to_csv(train, index=False)
            with self.assertRaisesRegex(ValueError, "does not match"):
                combine_visits(run, images, clinical)


if __name__ == "__main__":
    unittest.main()
