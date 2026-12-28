"""Aggregate report for the linked clinical and imaging dataset."""

from datetime import datetime
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from PyPDF2 import PdfReader

from .report_pages import BLUE, INK, LIGHT, RULE, SUB, TEAL, Page
from .run_files import RUN_FORMAT

REPORT = "OASIS2_Weeks_1_2_3_Report.pdf"
TITLE = "Explainable Multimodal Deep Learning for Early Prediction of Alzheimer’s Disease"
HEADINGS = ("Clinical and MRI data preparation", "Dataset verification")
SECTION = "OASIS-2    /    PART 1       PHASE 1    /    WEEKS 1–3"


def overview(data: dict, date: str) -> Page:
    clinical, imaging = data["clinical"], data["imaging"]
    page = Page(1, date, HEADINGS[0], TITLE, section=SECTION)
    page.banner(
        134,
        [
            (data["patients"], "patients with usable MRI"),
            (data["visits"], "linked clinical and MRI visits"),
            (clinical["features_verified"], "clinical features per visit"),
        ],
    )
    page.head(237, "How a visit enters the dataset")
    stages = [
        (
            "Match each MRI session to a clinical visit",
            [
                f"{clinical['passed_acquisitions']:,} acquisitions passed the technical checks. For each session, the first passing",
                "acquisition by filename was matched using both patient ID and MRI session ID.",
                f"{clinical['paired_visits']} of {clinical['clinical_visits']} visits matched. The other {clinical['unpaired_visits']} stay in the clinical audit.",
            ],
        ),
        (
            "Keep each patient in one split",
            [
                f"The split covers {clinical['clinical_patients']} clinical participants. Only visits with a matching scan and a",
                "recorded Clinical Dementia Rating (CDR) enter the feature matrices. Training",
                "visits alone determine missing-value replacements, scaling and category encoding.",
            ],
        ),
        (
            "Normalize the selected scan",
            [
                "Each 3D scan is reoriented to RAS+, resampled at equal spacing along all axes",
                "and standardized using its nonzero voxels. Each accepted image is saved as a",
                f"compressed NIfTI file. {imaging['valid_images']} scans passed and {imaging['failed']} were excluded.",
            ],
        ),
    ]
    for week, (title, lines) in enumerate(stages, 1):
        y = 272 + 98 * (week - 1)
        page.box(40, y, 63, 22, LIGHT)
        page.text(48, y + 5, f"WEEK 0{week}", 9, TEAL, True)
        page.text(116, y + 2, title, 11, INK, True)
        for j, line in enumerate(lines):
            page.text(116, y + 25 + 15 * j, line, 9.3, SUB)

    page.head(574, "What one row contains")
    page.note(
        601,
        [
            "The final manifest pairs a normalized MRI path with the clinical feature values from the same visit.",
            "It also records the patient ID, session ID, split, label, source path and hashes for both images.",
            "The original matrix row number keeps each feature vector traceable to its Week 2 export.",
        ],
    )
    page.box(40, 671, 515, 84, LIGHT)
    page.text(53, 682, "Research scope", 10, TEAL, True)
    page.text(
        53,
        701,
        "The label compares CDR = 0 with CDR > 0 at that visit. This phase prepares the data.\n"
        "No model was trained or evaluated. Testing early prediction would require a future outcome,\n"
        "a defined follow-up interval and a separate evaluation.",
        9.5,
    )
    return page


def verification(data: dict, date: str) -> Page:
    clinical, imaging = data["clinical"], data["imaging"]
    page = Page(
        2,
        date,
        HEADINGS[1],
        "Counts include only visits with a verified clinical feature row and a usable normalized scan.",
        section=SECTION,
    )
    rows = list(data["splits"].items())
    keys = ("patients", "visits", "class_0", "class_1")
    totals = [sum(values[k] for _, values in rows) for k in keys]
    table = [["Split", "Patients", "Visits", "CDR = 0", "CDR > 0"]]
    table.extend([name.title(), *(values[k] for k in keys)] for name, values in rows)
    table.append(["Total", *totals])
    for i, row in enumerate(table):
        y = 135 + i * 25
        if i in (0, 4):
            page.box(40, y, 515, 25, INK if i == 0 else LIGHT)
        else:
            page.box(40, y + 24, 515, 0.6, RULE)
        for j, (x, value) in enumerate(zip((50, 230, 319, 430, 543), row, strict=True)):
            page.text(x, y + 6, value, 10, "white" if i == 0 else INK, i in (0, 4), j > 0)

    page.head(285, "Coverage from source to final manifest")
    source = clinical["clinical_visits"]
    stages = (
        ("Clinical visits", source),
        ("Paired visits", clinical["paired_visits"]),
        ("Labeled visits", clinical["rows_verified"]),
        ("Final rows", data["visits"]),
    )
    for i, (name, count) in enumerate(stages):
        y = 314 + i * 21
        page.text(40, y, name, 9.5, INK, True)
        page.box(151, y + 2, 292, 8, RULE)
        page.box(151, y + 2, 292 * count / source, 8, BLUE if i < 3 else TEAL)
        page.text(555, y, f"{count:,}   ({count / source:.1%})", 9.5, INK, True, True)

    page.head(417, "Clinical features and split integrity")
    page.note(
        443,
        [
            "The five inputs are age, years of education, socioeconomic status, MMSE score and sex.",
            f"After preprocessing, {clinical['features_verified']} feature columns and {clinical['rows_verified']} visit labels matched the Week 2 arrays.",
            f"The split used seed {clinical['split_seed']}. Across splits, {sum(imaging['patient_overlap'].values())} patients and "
            f"{imaging['cross_partition_identical_images']} voxel hashes overlapped.",
            f"The source check matched {clinical['archive_files_verified']:,} extracted files to the Part 1 archive.",
        ],
    )

    page.head(529, "MRI geometry and training augmentation")
    shape = " × ".join(map(str, imaging["target_shape"]))
    sizes = imaging["spacing_mm"]
    spacing = f"{min(sizes):.3f}" if len(sizes) == 1 else f"{min(sizes):.3f}–{max(sizes):.3f}"
    aug = imaging["augmentation"]
    page.note(
        556,
        [
            f"{imaging['valid_images']} normalized scans have {shape} voxels in RAS+ orientation at {spacing} mm isotropic spacing.",
            "Each output was checked for finite values, spatial transforms and voxel integrity.",
            f"Training transforms use rotations up to {aug['degrees']:g}°, shifts up to {aug['translation']:g} voxels and "
            f"scale factors of {1 - aug['scale_delta']:.2f}–{1 + aug['scale_delta']:.2f}.",
            f"Intensity gain varies by up to {aug['gain_delta']:.0%}. Gaussian noise SD is {aug['noise_sd']:g}. "
            f"{imaging['augmented_validation_or_test_images']} validation or test scans were augmented.",
        ],
    )
    page.head(643, "Before using these data")
    page.note(
        670,
        [
            "Review the full scans and flagged clinical records. Technical checks cannot establish clinical quality.",
            "Exact hashes detect identical arrays but can miss near-duplicates. Coverage is limited to Part 1.",
            "Keep the visit manifest, scan paths, clinical features and image previews private.",
        ],
    )
    page.text(
        40,
        751,
        "Data source     OASIS-2 Longitudinal     /     Marcus et al. (2010)     /     doi.org/10.1162/jocn.2009.21407",
        8.5,
        TEAL,
        url="https://doi.org/10.1162/jocn.2009.21407",
    )
    return page


def build_report(path: Path, data: dict) -> None:
    date = datetime.strptime(data["run"], RUN_FORMAT).strftime("Clinical run   %d %b %Y")
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        with PdfPages(path, metadata={"Title": TITLE, "Author": "OASIS-2 data preparation"}) as pdf:
            for page in (overview(data, date), verification(data, date)):
                pdf.savefig(page.fig)
                page.fig.clear()
    with path.open("rb") as stream:
        pdf = PdfReader(stream, strict=True)
        if len(pdf.pages) != 2 or any(
            heading not in page.extract_text()
            for heading, page in zip(HEADINGS, pdf.pages, strict=True)
        ):
            raise ValueError("The combined report did not pass PDF validation.")
