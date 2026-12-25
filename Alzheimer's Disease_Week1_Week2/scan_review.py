"""Create an offline review sheet from central planes of the selected raw MRI arrays."""

import argparse
import base64
from pathlib import Path

import pandas as pd

from src.mri import load_volume
from src.preview import central_slices, render_viewer
from src.run_files import latest_run


def samples(path: Path) -> list[dict]:
    volume, spacing = load_volume(path)
    return [
        {
            "width": pixels.shape[1],
            "height": pixels.shape[0],
            "aspect": width / height,
            "data": base64.b64encode(pixels.tobytes()).decode("ascii"),
        }
        for pixels, width, height in central_slices(volume, spacing)
    ]


def generate(run: Path) -> None:
    paired = pd.read_csv(run / "week1/paired_dataset.csv").sort_values(["patient_id", "visit_day"])
    passed = pd.read_csv(run / "week1/mri_inventory.csv")
    counts = passed.loc[passed.qc.eq("PASS")].groupby("mri_id").size()
    rows = []
    for record in paired.itertuples():
        rows.append(
            dict(
                id=record.mri_id,
                file=record.acquisition,
                count=int(counts[record.mri_id]),
                planes=samples(Path(record.mri_path)),
            )
        )
        if len(rows) % 50 == 0:
            print(f"Read {len(rows)} volumes", flush=True)
    dest = run / "SCAN_REVIEW.html"
    render_viewer("scan_review.html", rows, dest)
    print(f"Created {dest} for {len(rows)} sessions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    generate(args.run or latest_run())
