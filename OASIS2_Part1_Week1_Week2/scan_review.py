"""Create an offline review sheet from central planes of the selected raw MRI arrays."""
from pathlib import Path
import argparse
import base64
import json

import numpy as np
import pandas as pd

from src.mri import load_volume

BASE = Path(__file__).resolve().parent


def samples(path):
    volume, spacing = load_volume(path)
    planes = [np.take(volume, size // 2, axis=axis).T for axis, size in enumerate(volume.shape)]
    # Common display window across the three planes of this volume. No file is changed.
    low, high = np.percentile(np.concatenate([s.ravel() for s in planes]), [0.1, 99.9])
    if high <= low:
        low, high = float(volume.min()), float(volume.max())
    result = []
    for axis, plane in enumerate(planes):
        dx, dy = [mm for i, mm in enumerate(spacing) if i != axis]
        values = np.clip((plane.astype(float) - low) * 255 / (high - low), 0, 255).astype('u1')
        h, w = values.shape
        result.append(dict(width=w, height=h, aspect=w*dx/(h*dy),
                           data=base64.b64encode(values.tobytes()).decode('ascii')))
    return result


def generate(run):
    paired = pd.read_csv(run / 'week1/paired_dataset.csv').sort_values(['patient_id', 'visit_day'])
    passed = pd.read_csv(run / 'week1/mri_inventory.csv')
    counts = passed.loc[passed.qc.eq('PASS')].groupby('mri_id').size()
    rows = []
    for record in paired.itertuples():
        rows.append(dict(id=record.mri_id, file=record.acquisition, count=int(counts[record.mri_id]),
                         planes=samples(Path(record.mri_path))))
        if len(rows) % 50 == 0:
            print(f'Read {len(rows)} volumes', flush=True)
    template = (BASE / 'src/scan_review.html').read_text(encoding='utf-8')
    data = json.dumps(rows, separators=(',', ':')).replace('<', '\\u003c')
    dest = run / 'SCAN_REVIEW.html'
    dest.write_text(template.replace('/*VOLUMES*/', data), encoding='utf-8')
    print(f'Created {dest} for {len(rows)} sessions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    generate(args.run or Path((BASE / 'outputs/latest_run.txt').read_text(encoding='utf-8')))
