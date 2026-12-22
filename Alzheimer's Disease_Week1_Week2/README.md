# OASIS-2 Part 1 reproduction guide

[Project overview](../README.md) · [Example report](../OASIS2_Weeks_1_2_Report.pdf) · [Aggregate results](../aggregate_results/)

This directory contains the first two weeks of data preparation and verification. Run the commands below from this directory. The test suite uses synthetic data. To reproduce the research workflow, supply your own authorized OASIS-2 files.

## Quick start (Windows / VS Code)
1. Open `Alzheimer's Disease_Week1_Week2` inside your local copy of the repository. A short checkout path helps keep extracted filenames within Windows path limits.
2. Install Python 3.11 or 3.12 (64-bit recommended) from https://www.python.org/downloads/ and enable Add Python to PATH. Python 3.11 should be a current patched release; Python 3.12 is preferred.
3. Put the longitudinal clinical table in `data/input/`. Either keep `OAS2_RAW_PART1.tar.gz` there too or put its full path on a single line in `data/input/archive_path.txt`. Use only one archive location. The launcher reads the compressed file directly. Keep other archives and extracted sessions outside the input folder.
4. Double-click `RUN_WEEK1_WEEK2.bat`. The first run creates a virtual environment and installs dependencies (internet required). Then both weeks run automatically. Open `outputs/latest_run.txt` to find the newest report folder. Inspect `status.json` first.

Required inputs (only these two files):

```
data/input/
  OAS2_RAW_PART1.tar.gz
  oasis_longitudinal.csv
```

Instead of the CSV you may provide the official OASIS-2 longitudinal demographics XLS/XLSX spreadsheet. Do not add Part 2, other archives or extracted MRI copies. The launcher extracts Part 1 automatically to `data/extracted_cache` and reuses successful extraction. The full release contains 150 participants and 373 MRI sessions; **Part 1 is a subset, not the full release.** No expected Part 1 count is assumed. Reports calculate actual coverage, list missing matches and retain clinical follow-up where available. Week 2 uses paired labeled records for supervised data. No missing MRI is fabricated. Leave enough free disk space for the extracted archive; check actual extraction size. Source files are not modified.

Clinical spreadsheet: https://sites.wustl.edu/oasisbrains/home/oasis-2/ (official preferred), or https://www.kaggle.com/datasets/jboysen/mri-and-alzheimers (download/extract CSV separately). Only use authorized data; do not upload patient data to public repositories or AI services without permission.

### Terminal alternative
From the project folder in VS Code PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe review.py
.\.venv\Scripts\python.exe verify_archive.py
.\.venv\Scripts\python.exe make_report.py
.\.venv\Scripts\python.exe scan_review.py
```

For an external MRI archive, replace the `run.py` line with this command and keep the clinical table in `data/input`.

```powershell
.\.venv\Scripts\python.exe run.py --archive "D:\Datasets\OASIS2\OAS2_RAW_PART1.tar.gz"
```

`run.py` also accepts `--input`, `--output` and `--cache`. Keep the cache outside the input folder. Each run writes a new timestamped directory. To review a specific run, pass `--run` with its directory to each of the four follow-up scripts. For a custom cache, also pass the subdirectory containing `.complete` to `verify_archive.py` as a positional argument.

## Reading the completed run

- `status.json` records the core pipeline results. `review.py` checks the clinical linkage, re-creates all numeric and categorical features from training statistics and compares the exported matrices. It writes `export_checks.json`, `week1/group_review.csv`, `week1/acquisition_count_review.csv` and `week1/excluded_raw_files.csv`. Group flags highlight differences between the supplied annotation and the pattern of visit-level CDR values. They do not change labels.
- `verify_archive.py` reads the entire archive again and checks the gzip trailer, file contents and file list against the cache. `source_integrity.json` records counts and input hashes. This takes several minutes.
- `make_report.py` uses these checks to produce `OASIS2_Weeks_1_2_Report.pdf` with aggregate results for this Part 1 dataset.
- `scan_review.py` generates `SCAN_REVIEW.html` locally. Open it in a browser and use **Save review CSV** before closing. The review marks are held in memory and the file contains private scan data. The three central slices show array axes and have no verified anatomical orientation. Inspect full volumes separately before training.

## What Week 01 does
- Reads a genuine OASIS-2 longitudinal CSV or XLS/XLSX sheet (not OASIS-1 cross-sectional data).
- Discovers original `OAS2_####_MR# / RAW / mpr-*.nifti.hdr` acquisitions and matching IMG payloads; supports similarly named NIfTI-1 single-file volumes. Scans all matching acquisitions, validates volume dimensions, datatype, spacing, finite and nonconstant voxel payload, and checks exact voxel hashes. Does not use OLD acquisitions.
- Validates subject IDs and MRI session IDs, removes exact duplicate clinical rows and quarantines conflicting or invalid IDs. Selects the first technically valid acquisition per session and joins on both identifiers, not age or diagnosis. Reports unpaired sessions and invalid images. Clinical visit numbers that differ from session suffixes are flagged for review, not silently changed.
- Reports patient and session pairing percentages, longitudinal coverage, observed follow-up span and observed CDR changes. OASIS-2 gives relative MR Delay days; calendar dates are not fabricated. Group is a trajectory annotation, never a visit-specific diagnosis. The selected primary task is binary CDR-based dementia-status classification; preserve severity labels for later work. Observed conversion statistics are exploratory and do not constitute a fixed-horizon prediction label.

## What Week 02 does
- Standardizes age and education (years), sex, SES (ordinal 1–5), MMSE (0–30) and known CDR severity categories. Source units are retained; invalid/missing data is audited. Numeric ranges are conservative project assumptions, not new clinical definitions. No imputation of labels, IDs or visit timing.
- Groups all accepted clinical visits by patient (including unmatched visits). Uses reproducible approximately 70/15/15 splits of paired labeled patients and separately assigns remaining clinical patients, with both target classes represented in the supervised paired subsets; fails clearly if insufficient cases. All paired MRI visits follow the same assignment. MRI-only IDs lacking verified clinical linkage remain unassigned and are not used for supervised training.
- Fits median/mode imputation, standard scaling and categorical one-hot encoding on training data only, then transforms validation/test. Excludes CDR, Group, identifiers, visit timing and derived MRI measures from feature matrices. MMSE may contribute to the CDR-related assessment; plan a sensitivity analysis without MMSE in later model development.
- Checks disjoint IDs and exact duplicate voxel data. Saves fitted pipeline, aligned arrays, split CSVs, feature names and verified imputation statistics.

## Output guide
```
outputs/
  latest_run.txt
  run_.../
    status.json
    week1/
      WEEK1_REPORT.md
      clinical_source_inventory.csv
      clinical_inventory.csv
      rejected_clinical_records.csv
      mri_inventory.csv
      mri_errors.csv
      duplicate_voxels.csv
      paired_dataset.csv
      unmatched_records.csv
      coverage_report.csv
      longitudinal_coverage.csv
      stage_distribution.csv
    week2/
      WEEK2_REPORT.md
      cleaning_audit.csv
      patient_split.csv
      clinical_all_visits_with_split.csv
      paired_all_visits_with_split.csv
      mri_acquisitions_with_split.csv
      split_summary.csv
      missing_by_split.csv
      training_imputer_statistics.csv
      feature_names.csv
      clinical_preprocessor.joblib
      train.csv / validation.csv / test.csv
      X_train.npy / X_validation.npy / X_test.npy
      y_train.npy / y_validation.npy / y_test.npy
      X_train.csv / X_validation.csv / X_test.csv
      verification.json
```
The `X_*` and `y_*` rows align exactly with their corresponding split CSV. `mri_path` in each manifest identifies the raw volume for subsequent CNN preprocessing. Keep paths valid by leaving the input or cache in place. Outputs contain patient IDs and clinical records, so keep them private.

## Completion and manual verification
Only report completion after inspecting actual generated results. `AUTOMATED CHECKS PASSED` indicates software checks, not independent confirmation of clinical provenance or MRI quality. Check the source/permissions, investigate excluded rows and unmatched IDs, compare a sample with official session metadata, and visually review the selected scans before training. The program verifies complete voxel payload readability using a small NIfTI-1/Analyze reader; it does not certify orientation, registration, acquisition quality or motion artifacts. Review scans using a medical image viewer (e.g. MRIcroGL or 3D Slicer) with the paired header and image intact. If a raw file uses another format, the report flags it; do not rename unsupported images to force a match. A calendar date, distinct MCI/AD diagnosis, or reliable future-risk model cannot be guaranteed from OASIS-2 alone. No CNN, MLP, SHAP or Grad-CAM training is performed because these are later phases.

## Tests
Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` from the directory containing `run.py`. The tests use temporary synthetic volumes and clinical rows. They cover extraction, archive selection, linkage, missingness, follow-up, patient separation, preprocessing, changed cache contents, voxel ordering, corrupted image payloads and modified matrices. The [verification notes](../aggregate_results/TEST_RESULTS.txt) distinguish these tests from the local dataset run.

## References
- Official OASIS-2: https://sites.wustl.edu/oasisbrains/home/oasis-2/
- Documented OASIS-2 RAW folder layout: https://aramislab.paris.inria.fr/clinica/docs/public/latest/Converters/OASIS2TOBIDS/
- OASIS-2 research: Marcus et al., *Open Access Series of Imaging Studies: Longitudinal MRI Data in Nondemented and Demented Older Adults*, J Cogn Neurosci, 2010; DOI: 10.1162/jocn.2009.21407.
