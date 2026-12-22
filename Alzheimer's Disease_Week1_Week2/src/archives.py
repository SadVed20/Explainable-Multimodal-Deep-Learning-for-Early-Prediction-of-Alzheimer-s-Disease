"""Extract local archives to a separate cache. Never modify source files."""
from pathlib import Path
import hashlib
import shutil
import tarfile
import zipfile
import subprocess
import os


def cache_path(archive_path: Path, cache: Path):
    stat = archive_path.stat()
    key = hashlib.sha256(f'{archive_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}'.encode()).hexdigest()[:12]
    return cache / (archive_path.name + '-' + key)


def prepare(root: Path, cache: Path, archive_path: Path | None = None):
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    roots = [root]
    archives = [archive_path] if archive_path is not None else [p for p in root.rglob('*') if p.is_file() and p.name.lower().endswith(('.tar.gz', '.tgz', '.tar', '.zip', '.rar', '.7z'))]
    for p in sorted(archives):
        dest = cache_path(p, cache)
        marker = dest / '.complete'
        if marker.exists():
            roots.append(dest)
            continue
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir()
        print(f'Extracting {p.name} (large archives may take time)...', flush=True)
        try:
            if p.name.lower().endswith(('.tar.gz', '.tgz', '.tar')):
                with tarfile.open(p, 'r:*') as archive:
                    for index, m in enumerate(archive, 1):
                        if not (m.isfile() or m.isdir()):
                            raise ValueError(f'Unsupported archive entry: {m.name}')
                        archive.extract(m, dest, filter='data')
                        if index % 200 == 0:
                            print(f'Extracted {index} entries', flush=True)
            elif p.suffix.lower() == '.zip':
                with zipfile.ZipFile(p) as archive:
                    for m in archive.infolist():
                        target = (dest / m.filename).resolve()
                        if not target.is_relative_to(dest.resolve()):
                            raise ValueError('Unsafe archive path: ' + m.filename)
                        if (m.external_attr >> 16) & 0o170000 == 0o120000:
                            raise ValueError('Archive symlink not supported')
                    archive.extractall(dest)
            else:
                # External extraction is optional; only use trusted OASIS archives.
                exe = shutil.which('7z') or shutil.which('7zz')
                for env in ('ProgramFiles', 'ProgramFiles(x86)'):
                    candidate = Path(os.environ.get(env, '')) / '7-Zip' / '7z.exe'
                    if not exe and candidate.is_file():
                        exe = str(candidate)
                if not exe:
                    raise RuntimeError('RAR/7z requires 7-Zip (https://www.7-zip.org/). Install it or manually extract the archive and move the archive outside data/input.')
                subprocess.run([exe, 'x', '-y', f'-o{dest.resolve()}', str(p.resolve())], check=True)
            marker.write_text('complete\n', encoding='utf-8')
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        roots.append(dest)
    return roots
