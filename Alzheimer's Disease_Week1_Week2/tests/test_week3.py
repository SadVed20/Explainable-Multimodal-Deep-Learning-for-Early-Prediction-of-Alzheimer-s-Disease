"""Week 03 regression tests with synthetic MRI pairs and single-file NIfTI scans."""

import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from run_week3 import check_space, execute, prepare_one, select_sessions
from src.mri import voxel_digest
from src.run_files import read_json
from src.week3_augmentation import Augmentation, augment_training
from src.week3_mri_preprocessing import load_source, normalize, target_grid
from src.week3_verification import LeakageError, read_rows, visualize, write_rows

SHAPE = (16, 16, 16)
AFFINE = np.array([[0, 0, -2, 10], [1, 0, 0, -4], [0, 1, 0, -6], [0, 0, 0, 1.0]])


def scan(path, seed, *, invalid=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((12, 14, 8, 1), np.float32)
    data[1:-1, 1:-1, 1:-1, 0] = np.random.default_rng(seed).uniform(2, 50, (10, 12, 6))
    if invalid == "constant":
        data.fill(0)
    if invalid == "nonfinite":
        data[1, 2, 2, 0] = np.inf
    image = nib.Nifti1Image(data, AFFINE)
    image.header.set_xyzt_units("mm")
    image.set_sform(AFFINE, 0 if invalid == "uncoded" else 1)
    image.set_qform(
        np.eye(4) if invalid == "conflict" else AFFINE, 0 if invalid == "uncoded" else 1
    )
    nib.save(image, path)
    return voxel_digest(data)


def table(path, rows):
    write_rows(path, rows, list(rows[0]))


class Week3Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.week2 = self.root / "week2"
        self.week2.mkdir()
        self.out = self.root / "out"
        self.records = []
        self.assignments = []
        for i, (split, ext) in enumerate(
            zip(("train", "validation", "test"), (".hdr", ".nii.gz", ".nii"), strict=True)
        ):
            pid = f"OAS2_{i:04d}"
            self.assignments.append(dict(patient_id=pid, split=split))
            for visit in range(1, 3 if i == 0 else 2):
                mid = f"{pid}_MR{visit}"
                path = self.root / mid / "RAW" / f"mpr-1{ext}"
                digest = scan(path, 10 * i + visit)
                self.records.append(
                    dict(
                        patient_id=pid,
                        mri_id=mid,
                        target=str(i % 2),
                        split=split,
                        mri_path=str(path),
                        voxel_sha256=digest,
                    )
                )
            table(self.week2 / f"{split}.csv", [r for r in self.records if r["split"] == split])
        table(self.week2 / "patient_split.csv", self.assignments)
        table(self.week2 / "clinical_all_visits_with_split.csv", self.records)
        table(self.week2 / "mri_acquisitions_with_split.csv", self.records)

    def test_asl_pair_ras_center_spacing_and_normalization(self):
        row = {}
        img = load_source(Path(self.records[0]["mri_path"]).with_suffix(".img"), row)
        self.assertEqual(row["original_orientation"], "ASL")
        self.assertEqual(nib.aff2axcodes(img.affine), ("R", "A", "S"))
        self.assertEqual(row["voxel_sha256"], self.records[0]["voxel_sha256"])
        for step in (None, 0.8, 1.6):
            grid = target_grid(img, SHAPE, step)
            np.testing.assert_allclose(nib.affines.voxel_sizes(grid), step or 1)
            np.testing.assert_allclose(
                nib.affines.apply_affine(grid, np.array(SHAPE) / 2 - 0.5),
                nib.affines.apply_affine(AFFINE, [5.5, 6.5, 3.5]),
            )
            data = normalize(img, SHAPE, grid)
            self.assertEqual(data.shape, SHAPE)
            self.assertTrue(np.isfinite(data).all())
            self.assertAlmostEqual(data[data != 0].mean(), 0, places=5)
            self.assertAlmostEqual(data[data != 0].std(), 1, places=5)
            if step == 1.6:
                self.assertFalse(data[0].any())

    def test_orientation_and_bad_data_are_recorded(self):
        record = self.records[-1]
        path = Path(record["mri_path"])
        for invalid in ("uncoded", "conflict", "nonfinite", "constant", "truncated"):
            with self.subTest(invalid=invalid):
                scan(path, 3, invalid=invalid)
                if invalid == "truncated":
                    path.write_bytes(path.read_bytes()[:100])
                row = prepare_one(record, {}, self.out / "scan.nii.gz", SHAPE, None, None)
                self.assertEqual(row["status"], "FAILED")
                self.assertTrue(row["error"])
                if invalid in ("conflict", "uncoded"):
                    self.assertEqual(row["orientation_status"], "FLAGGED")

    def test_training_only_and_reproducibility(self):
        a = np.zeros(SHAPE, dtype=np.float32)
        a[4:-4, 4:-4, 4:-4] = 1
        train = self.records[0]
        first, info = augment_training(a, train)
        self.assertTrue(info["augmented"])
        for k in ("patient_id", "mri_id", "split", "target"):
            self.assertEqual(info[k], train[k])
        np.testing.assert_array_equal(first, augment_training(a, train)[0])
        self.assertFalse(np.array_equal(first, augment_training(a, train, epoch=1)[0]))
        self.assertFalse(np.shares_memory(a, first))
        self.assertEqual(first[0, 0, 0], 0)
        for record in self.records[-2:]:
            with self.assertRaisesRegex(ValueError, "train"):
                augment_training(a, record)
        with self.assertRaises(ValueError):
            Augmentation(degrees=6)

    def test_conflicting_patient_assignment_stops_run(self):
        conflict = dict(self.assignments[0], split="test")
        table(self.week2 / "patient_split.csv", [*self.assignments, conflict])
        with self.assertRaises(LeakageError):
            select_sessions(self.week2, "week2")

    def test_duplicate_source_stops_run_even_when_week2_hashes_differ(self):
        scan(Path(self.records[-1]["mri_path"]), 1)
        with self.assertRaisesRegex(LeakageError, "Identical MRI"):
            execute(self.root, self.out, source="week2", shape=SHAPE)

    def test_part2_matches_clinical_ids_without_resplitting(self):
        part2 = self.root / "OAS2_RAW_PART2"
        r = self.records[-1]
        mid = r["patient_id"] + "_MR2"
        path = part2 / mid / "RAW/mpr-1.nii.gz"
        scan(path, 31)
        table(
            self.week2 / "clinical_all_visits_with_split.csv", [*self.records, dict(r, mri_id=mid)]
        )
        with patch("run_week3.prepare", side_effect=AssertionError("Unexpected extraction")):
            sessions, _, _ = select_sessions(self.week2, "part2", part2)
        self.assertEqual(list(sessions), [mid])
        self.assertEqual(sessions[mid]["split"], "test")
        self.assertEqual(sessions[mid]["mri_path"], str(path))
        self.assertEqual(sessions[mid]["target"], r["target"])

    def test_preflight_disk_limit(self):
        with self.assertRaisesRegex(OSError, "Insufficient disk"):
            check_space(self.root, shutil.disk_usage(self.root).total + 1)

    def test_local_part2_archive_and_cache_reuse(self):
        archive = self.root / "OAS2_RAW_PART2.tar.gz"
        record = self.records[-1]
        mid = record["mri_id"]
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(record["mri_path"], arcname=f"OAS2_RAW_PART2/{mid}/RAW/mpr-1.nii")
        with (
            patch("run_week3.PROJECT", self.root),
            patch("run_week3.CACHE", self.root / "data/extracted_cache"),
            patch("run_week3.check_space"),
        ):
            first, _, _ = select_sessions(self.week2, "part2", archive)
            self.assertEqual(list(first), [mid])
            self.assertTrue(Path(first[mid]["mri_path"]).is_file())
            with patch("run_week3.prepare", side_effect=AssertionError("Repeated extraction")):
                cached, _, _ = select_sessions(self.week2, "part2", archive)
                self.assertEqual(cached, first)

    def test_reject_invalid_spacing_before_nibabel_repairs_it(self):
        path = Path(self.records[-1]["mri_path"])
        header = nib.load(path).header.copy()
        header["pixdim"][1] = -1
        with path.open("r+b") as stream:
            stream.write(header.binaryblock)
        with self.assertRaisesRegex(ValueError, "voxel spacing"):
            load_source(path, {})

    def test_preview_uses_training_record_regardless_of_order(self):
        rows = [
            prepare_one(r, {}, self.root / f"{r['mri_id']}.nii.gz", SHAPE, None, None)
            for r in reversed(self.records)
        ]
        with patch("src.week3_verification.save_figure"):
            preview = visualize(self.out, rows, Augmentation(), preview=True)
        self.assertEqual(preview, self.records[1]["mri_id"])

    def test_export_report_cache_and_exclusions(self):
        def run():
            return execute(self.root, self.out, source="week2", shape=SHAPE)

        self.assertEqual(run(), 0)
        manifests = self.out / "manifests"
        self.assertEqual(len(list(manifests.glob("*.csv"))), 6)
        self.assertEqual(len(read_rows(manifests / "orientation_checks.csv")), 4)
        self.assertEqual(
            read_rows(manifests / "patient_image_manifest.csv")[0]["valid_images"], "2"
        )
        self.assertEqual(len(list((self.out / "visualizations").glob("*.png"))), 4)
        rows = read_rows(manifests / "train_image_manifest.csv")
        image = nib.load(rows[0]["processed_path"])
        self.assertEqual(image.shape, SHAPE)
        self.assertEqual(nib.aff2axcodes(image.affine), ("R", "A", "S"))
        self.assertEqual(image.header.get_xyzt_units()[0], "mm")
        self.assertEqual(rows[0]["status"], "PROCESSED")
        Path(rows[1]["processed_path"]).write_bytes(b"corrupt cache")
        Path(self.records[-1]["mri_path"]).unlink()
        with patch("run_week3.visualize", return_value=None):
            self.assertEqual(run(), 1)
        self.assertEqual(
            [r["status"] for r in read_rows(manifests / "train_image_manifest.csv")],
            ["REUSED", "PROCESSED"],
        )
        self.assertEqual(len(read_rows(manifests / "preprocessing_errors.csv")), 1)
        self.assertEqual(read_rows(manifests / "test_image_manifest.csv"), [])
        result = read_json(self.out / "reports/verification.json")
        self.assertEqual(result["valid_images"], 3)
        self.assertEqual(result["partitions"]["test"]["failed"], 1)
        self.assertEqual(result["partitions"]["train"]["reused"], 1)
        self.assertEqual(result["cross_partition_identical_images"], 0)
        self.assertEqual(result["augmented_validation_or_test_images"], 0)


if __name__ == "__main__":
    unittest.main()
