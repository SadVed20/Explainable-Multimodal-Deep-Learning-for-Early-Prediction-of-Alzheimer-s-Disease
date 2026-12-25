"""Compare every extracted file byte for byte with the original Part 1 archive."""

import argparse
import gzip
import hashlib
import tarfile
from pathlib import Path

from src.archives import cache_path
from src.run_files import PROJECT as BASE
from src.run_files import latest_run, read_json, write_json


class Fingerprint:
    def __init__(self, file):
        self.file = file
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.file.read(size)
        self.digest.update(data)
        return data


def compare(archive: Path, cache: Path) -> dict:
    seen = set()
    total = 0
    cache = cache.resolve()
    with archive.open("rb") as source:
        reader = Fingerprint(source)
        with gzip.GzipFile(fileobj=reader, mode="rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as tar:
                for item in tar:
                    if item.isdir():
                        continue
                    target = (cache / item.name).resolve()
                    if not item.isfile() or not target.is_relative_to(cache) or target in seen:
                        raise ValueError(f"Unexpected archive member {item.name}")
                    if not target.is_file() or target.stat().st_size != item.size:
                        raise ValueError(f"Missing file or size mismatch for {item.name}")
                    with tar.extractfile(item) as original, target.open("rb") as copy:
                        while block := original.read(1024 * 1024):
                            if block != copy.read(len(block)):
                                raise ValueError(f"Contents differ for {item.name}")
                            total += len(block)
                    seen.add(target)
                    if len(seen) % 250 == 0:
                        print(f"Compared {len(seen)} files", flush=True)
            # Read to the gzip trailer so Python also validates the CRC and length.
            while stream.read(1024 * 1024):
                pass
    actual = {p.resolve() for p in cache.rglob("*") if p.is_file() and p != cache / ".complete"}
    if not seen or seen != actual:
        raise ValueError("Archive and cache file lists differ")
    return dict(
        archive_sha256=reader.digest.hexdigest(),
        files_identical=len(seen),
        extracted_bytes=total,
        gzip_crc_verified=True,
    )


def verify(run: Path, cache: Path | None = None) -> dict:
    """Verify the exact run being processed, independently of the latest-run pointer."""
    status = read_json(run / "status.json")
    archive = Path(status["archive"])
    result = compare(archive, cache or cache_path(archive, BASE / "data/extracted_cache"))
    with Path(status["clinical_table"]).open("rb") as f:
        result["clinical_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    print(result)
    write_json(run / "source_integrity.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cache", type=Path, nargs="?", help="Extraction directory containing .complete"
    )
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = args.run or latest_run()
    verify(run, args.cache)
