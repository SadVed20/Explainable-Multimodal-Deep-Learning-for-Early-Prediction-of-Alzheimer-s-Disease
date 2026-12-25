"""Synthetic integration tests. Never use generated arrays as research data."""

import json
import struct
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from review import review
from run import execute, resolve_archive
from src.mri import inspect_volume, load_volume
from verify_archive import compare


def make_scan(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    h = bytearray(348)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 4, 6, 7, 8, 1, 1, 1, 1)
    struct.pack_into("<2h", h, 70, 4, 16)
    struct.pack_into("<8f", h, 76, 1, 1, 1, 1, 1, 1, 1, 1)
    struct.pack_into("<3f", h, 108, 0, 1, 0)
    h[344:348] = b"ni1\x00"
    path.write_bytes(h)
    path.with_suffix(".img").write_bytes(
        np.random.default_rng(seed)
        .integers(0, 4096, size=336, dtype=np.int16)
        .astype("<i2")
        .tobytes()
    )


class PipelineTests(unittest.TestCase):
    def test_external_part1_pointer_is_relative_to_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inp = root / "input"
            inp.mkdir()
            archive = root / "OAS2_RAW_PART1.tar.gz"
            archive.touch()
            (root / "unrelated.zip").touch()
            (inp / "archive_path.txt").write_text("../OAS2_RAW_PART1.tar.gz\n")
            self.assertEqual(resolve_archive(inp), archive.resolve())
            (inp / "OAS2_RAW_PART2.tar.gz").touch()
            with self.assertRaisesRegex(ValueError, "exactly one OAS2_RAW_PART1"):
                resolve_archive(inp)

    def test_external_archive_rejects_other_parts_and_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "exactly one OAS2_RAW_PART1"):
                resolve_archive(root, root / "OAS2_RAW_PART2.tar.gz")
            with self.assertRaises(FileNotFoundError):
                resolve_archive(root, root / "OAS2_RAW_PART1.tar.gz")

    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            inp = root / "input"
            inp.mkdir()
            records = []
            for i in range(40):
                for j in (1, 2):
                    pid = f"OAS2_{i:04d}"
                    mid = f"{pid}_MR{j}"
                    cdr = 0 if i % 2 == 0 else 0.5
                    if i == 0 and j == 2:
                        cdr = 0.5
                    records.append(
                        {
                            "Subject ID": pid,
                            "MRI ID": mid,
                            "Group": "Converted"
                            if i == 0
                            else "Nondemented"
                            if i % 2 == 0
                            else "Demented",
                            "Visit": j,
                            "MR Delay": (j - 1) * 400,
                            "M/F": "M" if i % 2 else "F",
                            "Age": 65 + i % 20 + j,
                            "EDUC": None if i % 7 == 0 else 12,
                            "SES": None if i % 5 == 0 else 3,
                            "MMSE": 100 if i == 1 else 28,
                            "CDR": cdr,
                        }
                    )
                    if i < 30 and (i != 29 or j != 2):
                        make_scan(source / mid / "RAW/mpr-1.nifti.hdr", i * 2 + j)
            pd.DataFrame(records).to_csv(inp / "oasis_longitudinal.csv", index=False)
            with tarfile.open(inp / "OAS2_RAW_PART1.tar.gz", "w:gz") as f:
                f.add(source, arcname="part1")
            r = execute(inp, root / "outputs", root / "cache", synthetic=True)
            p = json.loads((r / "week2/verification.json").read_text())
            self.assertTrue(all(v == 0 for v in p["patient_overlap"].values()))
            self.assertEqual(pd.read_csv(r / "week1/coverage_report.csv").paired_visits.iloc[0], 59)
            self.assertEqual(
                pd.read_csv(
                    r / "week1/coverage_report.csv"
                ).clinical_patients_without_paired_mri.iloc[0],
                10,
            )
            self.assertEqual(len(pd.read_csv(r / "week2/patient_split.csv")), 40)
            self.assertIn("Part 1 subset", json.loads((r / "status.json").read_text())["week1"])
            self.assertEqual(
                pd.read_csv(r / "week1/longitudinal_coverage.csv")
                .outcome_observed.eq("observed conversion")
                .sum(),
                1,
            )
            self.assertEqual(
                pd.read_csv(r / "week2/clinical_all_visits_with_split.csv")
                .groupby("patient_id")
                .split.nunique()
                .max(),
                1,
            )
            self.assertEqual(
                sum(
                    len(np.load(r / "week2" / f"y_{n}.npy"))
                    for n in ["train", "validation", "test"]
                ),
                59,
            )
            self.assertEqual(
                json.loads((r / "status.json").read_text())["week2"], "AUTOMATED CHECKS PASSED"
            )
            self.assertEqual(review(r)["rows_verified"], 59)
            cache = next((root / "cache").iterdir())
            self.assertEqual(compare(inp / "OAS2_RAW_PART1.tar.gz", cache)["files_identical"], 118)
            matrix = r / "week2/X_test.npy"
            values = np.load(matrix)
            values[0, 0] += 1
            np.save(matrix, values)
            with self.assertRaises(AssertionError):
                review(r)

    def test_volume_order_and_spacing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mpr-1.nifti.hdr"
            make_scan(p, 3)
            np.arange(336, dtype="<i2").tofile(p.with_suffix(".img"))
            values, spacing = load_volume(p)
            self.assertEqual(values.shape, (6, 7, 8))
            self.assertEqual(spacing, (1, 1, 1))
            self.assertEqual(values[1, 2, 3], 1 + 6 * 2 + 42 * 3)

    def test_cache_change_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cache = root / "cache"
            cache.mkdir()
            path = cache / "test"
            path.write_bytes(b"123")
            archive = root / "OAS2_RAW_PART1.tar.gz"
            with tarfile.open(archive, "w:gz") as f:
                f.add(path, "test")
            path.write_bytes(b"124")
            with self.assertRaisesRegex(ValueError, "Contents differ"):
                compare(archive, cache)

    def test_part2_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            inp = root / "input"
            inp.mkdir()
            (inp / "OAS2_RAW_PART2.tar.gz").touch()
            with self.assertRaisesRegex(ValueError, "exactly one OAS2_RAW_PART1"):
                execute(inp, root / "outputs", root / "cache", synthetic=True)

    def test_truncated_voxels(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mpr-1.nifti.hdr"
            make_scan(p, 1)
            self.assertEqual(inspect_volume(p)["shape"], "6x7x8")
            p.with_suffix(".img").write_bytes(b"123")
            with self.assertRaises(ValueError):
                inspect_volume(p)

    def test_missing_companion(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mpr-1.nifti.hdr"
            make_scan(p, 2)
            p.with_suffix(".img").unlink()
            with self.assertRaises(FileNotFoundError):
                inspect_volume(p)


if __name__ == "__main__":
    unittest.main()
