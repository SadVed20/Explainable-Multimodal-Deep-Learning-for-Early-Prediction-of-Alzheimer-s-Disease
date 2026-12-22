"""Render an aggregate two-page PDF from the verified OASIS-2 Part 1 outputs."""
from pathlib import Path
import argparse
from datetime import datetime
import json

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import pandas as pd

BASE = Path(__file__).resolve().parent
INK, SUB, TEAL, BLUE, LIGHT, RULE = '#132e43', '#425d6f', '#087763', '#365b9d', '#eaf4f2', '#d5e0e5'
W, H = 595, 842
mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})


class Page:
    def __init__(self, number, date, title, subtitle):
        self.fig = Figure(figsize=(W/72, H/72), facecolor='white')
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.box(0, 0, W, 7, TEAL)
        self.text(40, 33, f'OASIS-2    /    PART 1      +      WEEK 0{number}', 9, TEAL, True)
        self.text(555, 33, date, 9, SUB, right=True)
        self.text(40, 65, title, 24, INK, True)
        self.text(40, 101, subtitle, 10, SUB)
        self.box(40, 789, 515, 1, RULE)
        self.text(40, 804, 'OASIS-2   /   Research data preparation                                     Aggregate results', 8, SUB)
        self.text(555, 804, f'{number}   /   2', 8, TEAL, True, True)

    def text(self, x, y, s, size=10, color=INK, bold=False, right=False, url=None):
        self.ax.text(x, y, str(s), va='top', ha='right' if right else 'left', fontsize=size,
                     fontweight='bold' if bold else 'normal', color=color, linespacing=1.45, url=url)

    def box(self, x, y, w, h, color):
        self.ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0))

    def head(self, y, s):
        self.text(40, y, s, 13, INK, True)

    def note(self, y, lines):
        for i, line in enumerate(lines):
            self.text(40, y + i*16, line, 9.5, SUB)

    def banner(self, y, entries):
        self.box(40, y, 515, 77, LIGHT)
        for i, (value, label) in enumerate(entries):
            x = 54 + i*171
            self.text(x, y+12, value, 21, TEAL, True)
            self.text(x, y+47, label, 9, SUB)


def build(run, preview=False):
    w1, w2 = run / 'week1', run / 'week2'
    read = lambda name: json.loads((run / name).read_text(encoding='utf-8'))
    checked, files = read('export_checks.json'), read('source_integrity.json')
    if checked['result'] != 'PASS' or not files['gzip_crc_verified']:
        raise ValueError('Complete source and export verification before reporting.')
    date = datetime.strptime(run.name, 'run_%Y%m%d_%H%M%S_%f').strftime('%d %B %Y')
    cov = pd.read_csv(w1 / 'coverage_report.csv').iloc[0].to_dict()
    c = {k: int(v) for k, v in cov.items()}
    scans = pd.read_csv(w1 / 'mri_inventory.csv')
    matched = pd.read_csv(w1 / 'paired_dataset.csv')
    follow = matched.groupby('patient_id').visit_day.agg(lambda x: x.max()-x.min())
    group = matched.groupby('patient_id').size().value_counts().sort_index()
    counts = scans[scans.qc.eq('PASS')].groupby('mri_id').size().value_counts()
    splits = pd.read_csv(w2 / 'split_summary.csv')
    proof = read('week2/verification.json')
    training = pd.read_csv(w2 / 'training_imputer_statistics.csv').set_index('feature').training_impute_value
    extras = pd.read_csv(w1 / 'excluded_raw_files.csv')
    stages = matched.cdr.value_counts().sort_index()
    if sum(proof['patient_overlap'].values()) or proof['exact_voxel_duplicate_cross_split']:
        raise ValueError('Review split overlap before reporting.')
    excluded_pairs = extras.same_voxels_as.notna().sum()
    failures = 'All passed technical checks.' if not c['mri_entries_failed'] else f"{c['mri_entries_failed']} failed technical checks."
    p = Page(1, date, 'MRI and clinical coverage', 'Participant and session IDs link each clinical visit to one selected MRI acquisition.')
    p.banner(135, [(c['paired_patients'], 'paired participants'), (c['paired_visits'], 'paired visits'),
                   (c['mri_acquisitions_passed'], 'standard scans passed')])
    p.head(238, 'How much of the clinical table has imaging?')
    for i, (key, label) in enumerate([('patients', 'Participants'), ('visits', 'Visits')]):
        num = c['paired_' + key]
        den = c['clinical_patients'] if i == 0 else c['clinical_accepted_visits']
        y = 270 + 28*i
        p.text(40, y, label, 10, INK, True)
        p.box(130, y+1, 263, 10, RULE)
        p.box(130, y+1, 263*num/den, 10, TEAL)
        p.text(555, y, f'{num} of {den}    ({100*num/den:.2f}%)', 10, INK, True, True)
    p.note(331, [
        f"Clinical records matched {c['paired_visits']} of {c['mri_sessions_found']} MRI sessions. The clinical table also includes",
        f"{checked['missing_mri_visits']} unpaired visits. We kept them in the inventory and excluded them from the matrices."])
    p.head(390, 'Repeat visits and follow-up')
    p.note(419, [
        f"{c['paired_longitudinal_patients']} participants have at least two dated MRI visits. Median follow-up was {follow.median():,.0f} days",
        f"(range {follow.min():,.0f}–{follow.max():,.0f} days), measured from each person’s first to last paired visit.",
        '   ·   '.join(f'{n} with {v} visits' for v, n in group.items()) + '.'])
    p.head(497, 'Clinical Dementia Rating (CDR) at each paired visit')
    for i, (level, n) in enumerate(stages.items()):
        y = 527 + i*20
        p.text(40, y, f'CDR {level:g}', 9.5, INK, True)
        p.box(114, y+1, 307*n/stages.max(), 9, TEAL if level == 0 else BLUE)
        label = 'visit' if n == 1 else 'visits'
        p.text(555, y, f'{n} {label}    ({100*n/len(matched):.1f}%)', 9.5, INK, right=True)
    p.note(625, [
        f"Of {c['baseline_zero_with_paired_mri_and_followup']} participants with a paired baseline CDR of zero and follow-up,",
        f"{c['observed_converters_with_paired_baseline']} later had a positive CDR. Follow-up intervals vary, so this count is descriptive."])
    p.head(681, 'Acquisition checks')
    p.note(708, [
        f"{files['files_identical']:,} extracted files matched the archive byte for byte. The gzip integrity check passed.",
        f"{counts.get(4,0)} sessions had four standard scans, {counts.get(3,0)} had three and {counts.get(2,0)} had two. {failures}",
        'Checks covered dimensions, voxel spacing, data type, complete payloads and finite, varying values.',
        'The first passing acquisition by filename represents each session. Visual review remains pending.'])

    q = Page(2, date, 'Training data and verification', 'All visits from each participant stay together. The matrices include only paired visits with a CDR.')
    q.head(142, 'Paired participants and visits by split')
    headers = ['Split', 'Participants', 'Visits', 'CDR = 0', 'CDR > 0']
    xs = [51, 231, 316, 424, 544]
    table = splits[['paired_labeled_patients', 'paired_labeled_visits', 'class_0', 'class_1']]
    body = [[name.title(), *row] for name, row in zip(splits.split, table.to_numpy())]
    for i, row in enumerate([headers] + body + [['Total', *table.sum().tolist()]]):
        y = 170 + i*27
        if i in (0, 4):
            q.box(40, y, 515, 27, INK if i == 0 else LIGHT)
        else:
            q.box(40, y+26, 515, 0.6, RULE)
        for j, (x, cell) in enumerate(zip(xs, row)):
            q.text(x, y+7, cell, 9.5, 'white' if i == 0 else INK, i in (0, 4), j > 0)
    q.note(324, [
        'No participant or identical voxel data appeared in multiple splits.',
        f"The split uses seed {proof['split_seed']}. The target compares zero with positive CDR at the same visit."])
    q.head(378, 'Training-only preprocessing')
    q.note(405, [
        'The inputs are age, education, socioeconomic status (SES), MMSE score and sex.',
        f"{matched.ses.isna().sum()} paired visits lack SES. The training median of {float(training['ses']):g} fills those values. A separate indicator",
        'retains the missingness information. Numeric columns use training means and standard deviations.',
        'Sex uses one-hot encoding. IDs, visit timing, group, CDR and MRI measurements are excluded.',
        f"Recomputing all {checked['features_verified']} columns and labels reproduced the saved arrays for {checked['rows_verified']} visits.",
        'The MRI paths point to the raw data. The feature matrices contain clinical variables only.'])
    q.head(527, 'Review before training')
    q.note(555, [
        f"{checked['group_review_all']} participants in the full table, including {checked['group_review_paired']} in Part 1, have group labels that differ from",
        'their observed CDR pattern. The source values are preserved in the clinical inventory.',
        f"The inventory excludes {len(extras)} nonstandard RAW files. The exclusion log records each file",
        'and identifies one extra volume with identical voxel data to a standard scan.' if excluded_pairs == 1
        else f'and identifies {excluded_pairs} extra volumes with identical voxel data to standard scans.',
        'Review the flagged records and unusual scan counts. Inspect full volumes in an MRI viewer.',
        'Confirm the clinical source and data-use permissions. Keep all participant records private.'])
    q.box(40, 665, 515, 62, LIGHT)
    q.text(52, 676, 'Scope of these results', 10, TEAL, True)
    q.text(52, 694, 'This work prepares data for research. No model was trained or evaluated. A same-visit CDR\nlabel cannot establish Alzheimer’s disease or predict future progression.', 9, INK)
    q.text(40, 744, 'Reference     Marcus et al. (2010)  ·  OASIS longitudinal MRI data  ·  doi.org/10.1162/jocn.2009.21407',
           8.5, TEAL, url='https://doi.org/10.1162/jocn.2009.21407')
    q.text(40, 761, 'Local sources     OAS2_RAW_PART1.tar.gz    /    oasis_longitudinal.csv', 8.5, SUB)
    output = run / 'OASIS2_Weeks_1_2_Report.pdf'
    with PdfPages(output, metadata={'Title':'OASIS-2 Part 1 | Weeks 1 and 2', 'Author':'OASIS-2 data preparation'}) as pdf:
        for i, page in enumerate([p, q], 1):
            pdf.savefig(page.fig)
            if preview:
                page.fig.savefig(run / f'page_{i}.png', dpi=106)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    build(args.run or Path((BASE / 'outputs/latest_run.txt').read_text(encoding='utf-8')), args.preview)
