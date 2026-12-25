"""Extract local archives to a separate cache. Never modify source files."""

import hashlib
import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory


def cache_path(archive_path: Path, cache: Path):
    stat = archive_path.stat()
    key = hashlib.sha256(
        f"{archive_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()
    ).hexdigest()[:12]
    return cache / (archive_path.name + "-" + key)


def extract_archive(p: Path, dest: Path) -> None:
    if p.name.lower().endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(p, "r:*") as archive:
            for index, m in enumerate(archive, 1):
                if not (m.isfile() or m.isdir()):
                    raise ValueError(f"Unsupported archive entry: {m.name}")
                archive.extract(m, dest, filter="data")
                if index % 200 == 0:
                    print(f"Extracted {index} entries", flush=True)
    elif p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as archive:
            for m in archive.infolist():
                target = (dest / m.filename).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise ValueError("Unsafe archive path: " + m.filename)
                if (m.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive symlink not supported")
            archive.extractall(dest)
    else:
        # External extraction is optional; only use trusted OASIS archives.
        exe = shutil.which("7z") or shutil.which("7zz")
        for env in ("ProgramFiles", "ProgramFiles(x86)"):
            candidate = Path(os.environ.get(env, "")) / "7-Zip" / "7z.exe"
            if not exe and candidate.is_file():
                exe = str(candidate)
        if not exe:
            raise RuntimeError(
                "RAR/7z requires 7-Zip (https://www.7-zip.org/). Install it or manually extract the archive and move the archive outside data/input."
            )
        subprocess.run([exe, "x", "-y", f"-o{dest.resolve()}", str(p.resolve())], check=True)


def prepare(root: Path, cache: Path, archive_path: Path | None = None) -> list[Path]:
    """Only reuse a completed extraction. Never remove pre-existing cache contents."""
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    roots = [root]
    suffixes = (".tar.gz", ".tgz", ".tar", ".zip", ".rar", ".7z")
    archives = (
        [archive_path]
        if archive_path
        else sorted(p for p in root.rglob("*") if p.is_file() and p.name.lower().endswith(suffixes))
    )
    for archive in archives:
        dest = cache_path(archive, cache)
        if (dest / ".complete").is_file():
            roots.append(dest)
            continue
        if dest.exists():
            raise FileExistsError(
                f"Incomplete extraction at {dest}. Choose an empty --cache directory."
            )

        print(f"Extracting {archive.name}...", flush=True)
        # Extract beside the final directory so the rename stays on the same volume.
        with TemporaryDirectory(dir=cache) as temp:
            staged = Path(temp) / "files"
            staged.mkdir()
            extract_archive(archive, staged)
            (staged / ".complete").write_text("complete\n", encoding="utf-8")
            staged.rename(dest)
        roots.append(dest)
    return roots
