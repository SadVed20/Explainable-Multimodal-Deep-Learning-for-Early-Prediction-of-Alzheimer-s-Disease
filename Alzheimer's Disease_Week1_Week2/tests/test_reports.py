"""Check report replacement and cleanup in isolated synthetic output directories."""

import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PyPDF2.errors import PdfReadError

import make_report as reports
from run import run_project


def example_pdf(text):
    stream = BytesIO()
    with PdfPages(stream, metadata={"Title": reports.TITLE}) as pdf:
        for heading in ("MRI and clinical coverage", "Training data and verification"):
            fig = Figure()
            fig.text(0.1, 0.8, heading)
            fig.text(0.1, 0.5, text)
            pdf.savefig(fig)
    return stream.getvalue()


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = example_pdf("Earlier run")
        cls.second = example_pdf("Updated results")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name).resolve()
        self.old = self.output / "run_20260101_120000_000000"
        self.new = self.output / "run_20260102_120000_000000"
        for run in (self.old, self.new):
            (run / "week1").mkdir(parents=True)
            (run / "week2").mkdir()
            (run / "status.json").write_text('{"dataset_scope":"PART 1 ONLY"}')
            (run / "week1/WEEK1_REPORT.md").write_text(
                "# Week 01 - Dataset inventory and linkage\n"
            )
            (run / "week2/WEEK2_REPORT.md").write_text(
                "# Week 02 - Cleaning and patient-disjoint preprocessing\n"
            )
        self.target = self.output / reports.REPORT
        self.latest = self.output / "latest_run.txt"
        self.latest.write_text(str(self.old))
        self.target.write_bytes(self.first)
        (self.old / reports.REPORT).write_bytes(self.first)

    def render(self, run, preview, output):
        output.write_bytes(self.second)

    def assert_previous_preserved(self):
        self.assertEqual(self.target.read_bytes(), self.first)
        self.assertEqual(self.latest.read_text(), str(self.old))
        self.assertTrue((self.old / reports.REPORT).exists())
        self.assertTrue((self.old / "week1/WEEK1_REPORT.md").exists())
        self.assertFalse(list(self.output.rglob("*.tmp*")))

    def test_publish_and_cleanup_preserve_other_files(self):
        unrelated = [
            self.old / "notes.pdf",
            self.old / "week1/coverage_report.csv",
            self.old / "week2/X_train.npy",
            self.old / "SCAN_REVIEW.html",
            self.output / "run_20250101_120000_000000" / reports.REPORT,
        ]
        for path in unrelated:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(self.first)
        with patch.object(reports, "build", self.render):
            self.assertEqual(reports.publish(self.new), self.target)
        self.assertEqual(self.target.read_bytes(), self.second)
        self.assertEqual(self.latest.read_text(), str(self.new))
        self.assertFalse((self.old / reports.REPORT).exists())
        for week in (1, 2):
            name = f"week{week}/WEEK{week}_REPORT.md"
            self.assertFalse((self.old / name).exists())
            self.assertTrue((self.new / name).is_file())
        for path in unrelated:
            self.assertEqual(path.read_bytes(), self.first)

    def test_invalid_pdf_keeps_last_success(self):
        def corrupt(run, preview, output):
            output.write_bytes(b"incomplete")

        with patch.object(reports, "build", corrupt), self.assertRaises(PdfReadError):
            reports.publish(self.new)
        self.assert_previous_preserved()

    def test_locked_pdf_or_pointer(self):
        replace = os.replace
        for locked in (self.target, self.latest):

            def replace_unless_locked(src, dst, locked=locked):
                if dst == locked:
                    raise PermissionError("File is open")
                replace(src, dst)

            with (
                patch.object(reports, "build", self.render),
                patch.object(os, "replace", replace_unless_locked),
            ):
                with self.assertRaises(PermissionError):
                    reports.publish(self.new)
            self.assert_previous_preserved()

    def test_failed_run_keeps_last_success(self):
        source = self.output / "empty"
        source.mkdir()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run_project(source, self.output, self.output / "cache")
        self.assert_previous_preserved()

    def test_old_run_cannot_replace_newer_results(self):
        self.latest.write_text(str(self.new))
        with (
            patch.object(reports, "build", self.render),
            self.assertRaisesRegex(ValueError, "newer"),
        ):
            reports.publish(self.old)
        self.assertEqual(self.target.read_bytes(), self.first)
        self.assertEqual(self.latest.read_text(), str(self.new))
