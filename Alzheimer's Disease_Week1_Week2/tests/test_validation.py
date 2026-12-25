"""Regression checks for input selection, cache safety and split integrity."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.archives import cache_path, prepare
from src.clinical import read_clinical
from src.partition import check_voxel_splits
from src.preview import render_viewer


class ValidationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_duplicate_normalized_identity_column(self):
        path = self.root / "clinical.csv"
        path.write_text(
            "Subject ID,MRI ID,MR ID,Visit,MR Delay,CDR\n"
            "OAS2_0001,OAS2_0001_MR1,OAS2_0001_MR2,1,0,0\n"
        )
        with self.assertRaisesRegex(ValueError, "Duplicate clinical columns.*mri_id"):
            read_clinical([self.root])

    def test_multiple_tables_are_never_selected_by_filename(self):
        for filename in ["demographics.csv", "clinical.csv"]:
            (self.root / filename).write_text(
                "Subject ID,MRI ID,Visit,MR Delay,CDR,Age,EDUC,SES,MMSE,M/F\n"
                "OAS2_0001,OAS2_0001_MR1,1,0,0,75,12,3,27,F\n"
            )
        with self.assertRaisesRegex(ValueError, "Multiple clinical tables"):
            read_clinical([self.root])

    def test_incomplete_cache_preserves_existing_files(self):
        archive = self.root / "OAS2_RAW_PART1.tar.gz"
        archive.touch()
        cache = self.root / "cache"
        dest = cache_path(archive, cache)
        dest.mkdir(parents=True)
        notes = dest / "notes.txt"
        notes.write_text("keep")
        with self.assertRaisesRegex(FileExistsError, "Incomplete extraction"):
            prepare(self.root / "input", cache, archive)
        self.assertEqual(notes.read_text(), "keep")

    def test_repeated_voxels_are_allowed_only_within_a_split(self):
        scans = pd.DataFrame({"voxel_sha256": ["same", "same"], "split": ["train", "train"]})
        check_voxel_splits(scans)
        scans.loc[1, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            check_voxel_splits(scans)

    def test_viewer_embeds_filenames_as_data(self):
        output = self.root / "index.html"
        name = "</script><b>unusual filename</b>"
        render_viewer("hdr_img.html", {"root": name, "rows": []}, output)
        html = output.read_text(encoding="utf-8")
        self.assertNotIn(name, html)
        self.assertIn(r"\u003c/script>", html)
