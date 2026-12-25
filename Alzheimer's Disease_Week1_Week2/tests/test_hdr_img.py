"""Small synthetic fixtures for the private HDR/IMG viewer."""

import csv
import gzip
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from show_hdr_img import generate
from src.mri import load_volume


def make_pair(folder, stem="mpr-1.nifti", endian=">", offset=0):
    folder.mkdir(parents=True, exist_ok=True)
    header = bytearray(348)
    struct.pack_into(endian + "i", header, 0, 348)
    struct.pack_into(endian + "8h", header, 40, 4, 6, 8, 4, 1, 0, 0, 0)
    struct.pack_into(endian + "2h", header, 70, 16, 32)
    struct.pack_into(endian + "4f", header, 76, -1, 1, 1, 1.25)
    struct.pack_into(endian + "f", header, 108, offset)
    header[123] = 10
    header[344:] = b"ni1\0"
    hdr = folder / (stem + ".hdr")
    hdr.write_bytes(header)
    values = np.arange(6 * 8 * 4, dtype="f4").astype(endian + "f4")
    hdr.with_suffix(".img").write_bytes(bytes(offset) + values.tobytes())
    return hdr


class PairViewerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "scans"
        self.raw = self.root / "OAS2_0001_MR1/RAW"
        self.output = Path(temp.name) / "report"

    def test_all_acquisitions_and_duplicate(self):
        make_pair(self.raw)
        make_pair(self.raw, "123-extra", endian="<")
        make_pair(self.root / "OAS2_0001_MR2/RAW", offset=16)
        rows = generate(self.root, self.output)
        self.assertEqual(len(rows), 3)
        first, extra, second = rows
        self.assertEqual(first["format"], "NIfTI-1 pair")
        self.assertEqual(first["byte_order"], "big")
        self.assertEqual(first["datatype"], "float32")
        self.assertEqual(first["spatial_unit"], "mm")
        self.assertEqual(first["spacing"], "1x1x1.25")
        self.assertEqual(first["shape"], "6x8x4")
        self.assertEqual(first["header_dimensions"], "6x8x4x1")
        self.assertEqual(first["expected_voxel_bytes"], 768)
        self.assertEqual(
            first["voxel_sha256"], hashlib.sha256(np.arange(192, dtype="<f4").tobytes()).hexdigest()
        )
        self.assertTrue(first["standard_mpr"])
        self.assertFalse(extra["standard_mpr"])
        self.assertEqual(extra["duplicate_of"], first["hdr_path"])
        self.assertEqual(second["mri_id"], "OAS2_0001_MR2")
        self.assertEqual(second["img_bytes"], 784)
        self.assertEqual(second["voxel_max_raw"], 191)
        self.assertEqual(len(list((self.output / "previews").glob("*.png"))), 9)
        for preview, size in zip(first["planes"], [(4, 8), (4, 6), (6, 8)], strict=True):
            with Image.open(self.output / preview["src"]) as image:
                self.assertEqual(image.size, size)
                self.assertGreater(image.getpixel((0, 0)), image.getpixel((0, size[1] - 1)))
        self.assertAlmostEqual(first["planes"][0]["width"], 5 / 8)
        with (self.output / "hdr_img_pairs.csv").open(encoding="utf-8-sig", newline="") as file:
            table = list(csv.DictReader(file))
        self.assertEqual([r["img_path"] for r in table], [r["img_path"] for r in rows])
        html = (self.output / "index.html").read_text(encoding="utf-8")
        data = html.split('id="viewer-data"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data)["rows"], rows)

    def test_missing_and_malformed_files_are_reported(self):
        make_pair(self.raw, "only-header").with_suffix(".img").unlink()
        make_pair(self.raw, "only-image").unlink()
        make_pair(self.raw, "bad-header").write_bytes(b"bad")
        make_pair(self.raw, "short").with_suffix(".img").write_bytes(b"bad")
        with make_pair(self.raw, "extra").with_suffix(".img").open("ab") as f:
            f.write(b"X")
        make_pair(self.raw)
        rows = generate(self.root, self.output)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(r["status"] == "PASS" for r in rows), 1)
        self.assertEqual(len(list((self.output / "previews").glob("*.png"))), 3)
        for fragment in [
            "Missing HDR",
            "Missing IMG",
            "Truncated header",
            "Truncated voxel",
            "Extra data",
        ]:
            self.assertTrue(any(fragment in r["error"] for r in rows), fragment)

    def test_compressed_case_insensitive_pair_and_ambiguity(self):
        hdr = make_pair(self.raw)
        img = hdr.with_suffix(".img")
        hdr.with_suffix(".HDR.gz").write_bytes(gzip.compress(hdr.read_bytes()))
        img.with_suffix(".IMG.gz").write_bytes(gzip.compress(img.read_bytes()))
        hdr.unlink()
        self.assertIn("Ambiguous IMG", generate(self.root, self.output)[0]["error"])
        img.unlink()
        (row,) = generate(self.root, self.output)
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["voxel_max_raw"], 191)

    def test_reader_accepts_either_half_and_rejects_ambiguous_pairs(self):
        hdr = make_pair(self.raw)
        img = hdr.with_suffix(".img")
        first, spacing = load_volume(hdr)
        second, img_spacing = load_volume(img)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(spacing, img_spacing)
        img.with_suffix(".img.gz").write_bytes(gzip.compress(img.read_bytes()))
        for path in (hdr, img):
            with self.assertRaisesRegex(ValueError, "Ambiguous IMG"):
                load_volume(path)

    def test_reader_rejects_extra_payload_bytes(self):
        hdr = make_pair(self.raw)
        with hdr.with_suffix(".img").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "Extra data"):
            load_volume(hdr)

    def test_single_file_reader_still_uses_offset(self):
        hdr = make_pair(self.raw)
        header = bytearray(hdr.read_bytes())
        header[344:] = b"n+1\0"
        struct.pack_into(">f", header, 108, 352)
        nii = hdr.with_suffix(".nii")
        nii.write_bytes(header + bytes(4) + hdr.with_suffix(".img").read_bytes())
        volume, spacing = load_volume(nii)
        self.assertEqual(volume[1, 2, 3], 1 + 6 * 2 + 6 * 8 * 3)
        self.assertEqual(spacing, (1, 1, 1.25))
