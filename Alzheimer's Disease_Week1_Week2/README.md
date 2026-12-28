# OASIS-2 data preparation guide

[Project overview](../README.md) · [Combined PDF report](../OASIS2_Weeks_1_2_3_Report.pdf) · [Aggregate results](../aggregate_results/)

Run the commands below from this directory. The test suite uses synthetic data. To reproduce the research workflow, supply your own authorized OASIS-2 files.

## Complete project (Weeks 1–3)

Run `..\RUN_PROJECT.bat` from here, or double-click [RUN_PROJECT.bat](../RUN_PROJECT.bat) in the
parent folder. For a new installation, follow steps 1–3 of the Windows setup below first.
The combined workflow uses Part 1 throughout and follows the exact scan selected for each
Week 2 clinical row. The separate Part 2 option below is independent of this workflow.

The runner verifies the saved clinical data, checks each MRI and writes
`outputs/final/multimodal_manifest.csv` and `outputs/final/verification.json`.
The CSV keeps the existing patient and MRI IDs, split, label, transformed clinical columns,
paths and voxel hashes. Use `processed_path` to load the normalized scan. The combined report
opens on Windows unless you pass `--no-open`. Exit code 2 means the report includes exclusions,
and 1 means processing stopped. Use `--rebuild` to create a new clinical run after input changes.

## Week 03 MRI preprocessing

The runner reads `outputs/latest_run.txt`. To process the scans that Week 02 selected, run a
smoke test first, then run the full set.

```powershell
.\RUN_WEEK3.bat --source week2 --smoke
.\RUN_WEEK3.bat --source week2
```

For Part 2, put `OAS2_RAW_PART2.tar.gz` or its extracted `OAS2_RAW_PART2` folder in `data/`
or Downloads and run `.\RUN_WEEK3.bat`. Use `--part2 "D:\OAS2_RAW_PART2"` for another location.
The runner reuses extracted files and stops if it cannot find Part 2.

Part 2 visits inherit labels and split assignments from `clinical_all_visits_with_split.csv`
and `patient_split.csv`. If Week 02 has no image path for a visit, the runner selects the
first matching MPRAGE filename in the session's `RAW` folder.

Open `outputs/week3/reports/WEEK3_REPORT.md` for counts, exclusions and slice previews.
Smoke tests use `outputs/week3/smoke/` and include one visit per available split.
An exit code of `2` means some scans were excluded. Check `manifests/preprocessing_errors.csv`.
An exit code of `1` means the run stopped. See `logs/week3.log`.

| Option | Effect |
| --- | --- |
| `--shape X Y Z` | Set the RAS+ output dimensions. The default is 96 × 96 × 96. |
| `--spacing-mm 2.5` | Fix the isotropic spacing and center crop or pad. By default the entire field of view fits. |
| `--no-preview` | Skip the training augmentation figure. |
| `--seed 42` | Set the random seed for the preview. |

`augment_training` in `src/week3_augmentation.py` takes a normalized volume and its training
manifest row. It returns a new array and the session metadata. Vary `epoch` or `draw` for
another sample. Validation and test records raise `ValueError`.

Run `python -m unittest discover -s tests -p test_week3.py -v` to test Week 03.

### View the processed scans with Python

Double-click `VIEW_WEEK3.bat` or run `.\.venv\Scripts\python.exe view_week3.py`.
Use the dropdown or **Previous** and **Next** to switch files. Scroll over a view or drag
its slider to change slices. **Center slices** resets all three views.

To open one scan, run `.\VIEW_WEEK3.bat OAS2_0001_MR1.nii.gz`. Add `--preview` to save
the central slices as a PNG under `outputs/week3/visualizations/` without opening a window.

## Weeks 01 and 02 quick start (Windows / VS Code)
1. Open `Alzheimer's Disease_Week1_Week2` inside your local copy of the repository. A short checkout path helps keep extracted filenames within Windows path limits.
2. Install Python 3.11 or 3.12 (64-bit recommended) from https://www.python.org/downloads/ and enable Add Python to PATH. Python 3.11 should be a current patched release; Python 3.12 is preferred.
3. Put the longitudinal clinical table in `data/input/`. Either keep `OAS2_RAW_PART1.tar.gz` there too or put its full path on a single line in `data/input/archive_path.txt`. Use only one archive location. The launcher reads the compressed file directly. Keep other archives and extracted sessions outside the input folder.
4. Double-click **`RUN_WEEK1_WEEK2.bat`**. The launcher uses the project virtual environment or a compatible Python installation. If dependencies are missing, it sets up a virtual environment and installs them. This may need internet access.
5. The latest verified [two-page PDF](../OASIS2_Weeks_1_2_Report.pdf) opens automatically on Windows. The run start time is at the top of both pages. `outputs/latest_run.txt` points to the private run folder.

### Automatic report replacement

Each run checks the clinical exports, compares the extracted files against the original archive, builds the private scan viewer and verifies both PDF pages. The previous PDF stays available during this process. On success the project replaces `OASIS2_Weeks_1_2_Report.pdf` in the repository root and removes the old generated PDF and Week 1 and 2 Markdown reports from earlier run folders. The project keeps the original data, prior inventories, audit files, matrices and scan viewers.

If a PDF reader locks the file, close it and retry. When all verification steps have already passed, `python make_report.py --run "outputs\run_..."` can finish publishing the checked run. Substitute the actual run name printed in the terminal. A newer published run takes precedence.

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
```

For an external MRI archive, replace the `run.py` line with this command and keep the clinical table in `data/input`.

```powershell
.\.venv\Scripts\python.exe run.py --archive "D:\Datasets\OASIS2\OAS2_RAW_PART1.tar.gz"
```

`run.py` runs all verification and reporting steps. Pass `--no-open` to suppress automatic PDF opening. You can also set `--input`, `--output` and `--cache`. A custom output directory keeps its own latest PDF and run history. Keep the cache outside the input folder. To inspect a particular run independently, pass `--run` with its directory to the relevant script. For a custom cache, also pass the subdirectory containing `.complete` to `verify_archive.py` as a positional argument.

## Open one MRI in VS Code

Press **Ctrl+Shift+P** and run **OASIS: Open Week 03 MRI**. Search by patient or session ID,
or open a `.nii.gz` file directly under `outputs/week3/processed_mri/`. Scroll over a view to
move through slices. Use the dropdown to enlarge one plane and **Open Week 03 scan…** to switch files.

The **MRI Slice Viewer** also loads the original `.nifti.hdr` and `.nifti.img` pairs.
If a tab shows a binary warning, right-click its tab, choose **Reopen Editor With…** and select
**MRI Slice Viewer**. If the command is missing after an update, run **Developer: Reload Window**.

To install the project’s viewer on another desktop VS Code installation, run these commands from this directory.

```powershell
python vscode-mri/build.py
code --install-extension .\outputs\oasis-mri-pair-viewer-1.1.0.vsix
```

The viewer reads a single 3D NIfTI-1 volume locally. It labels anatomical planes for the
axis-aligned RAS+ outputs and uses numbered axes for other orientations. Brightness changes
affect only the display.

## Browse all HDR and IMG pairs

After extraction, run the following command from this directory using the Python environment with the project dependencies installed.

```powershell
python show_hdr_img.py
```

Open **`outputs/hdr_img/index.html`** in a browser. Search for a session ID or either filename and use **Previous** and **Next** to step through every acquisition. Keep the adjacent `previews/` folder and `hdr_img_pairs.csv` with the HTML file. All three contain private data.

The script searches `data/extracted_cache/` recursively. Use `--root "D:\Scans"` to inspect a different extracted folder or a single session. Use `--output "D:\Private\ScanReport"` to keep a separate report. No clinical table is needed.

- Each row matches files by folder and full stem, including names such as `mpr-1.nifti.hdr` and `mpr-1.nifti.img`. The script includes nonstandard filenames and compressed pairs. It skips unrelated formats such as `.ima.gz`. Paths in the CSV are relative to the scanned folder.
- The `.hdr` describes how to read the `.img`. The reader checks the [NIfTI-1 format marker and header fields](https://github.com/NIFTI-Imaging/nifti_clib/blob/master/niftilib/nifti1.h). A final dimension of 1 in `256 × 256 × 128 × 1` represents one 3D volume. The CSV gives file sizes on disk and the expected byte count for the uncompressed voxel array.
- The script checks the entire raw image for the declared byte count and finite, nonconstant values. It keeps duplicate arrays visible and records a reference in `duplicate_of`. Missing, ambiguous or invalid pairs get a `FAIL` row with an explanation. The script exits with code 1 after writing a report with failures.
- Each preview shows three central slices with one brightness window per scan. Slice numbers start at 1. The browser uses the voxel spacing for display proportions. Array axes do not establish anatomical orientation. This report leaves the source files, session selection and clinical splits unchanged.

## Reading the completed run

- `status.json` records the core pipeline results. `review.py` checks the clinical linkage, re-creates all numeric and categorical features from training statistics and compares the exported matrices. It writes `export_checks.json`, `week1/group_review.csv`, `week1/acquisition_count_review.csv` and `week1/excluded_raw_files.csv`. Group flags highlight differences between the supplied annotation and the pattern of visit-level CDR values. They do not change labels.
- `verify_archive.py` reads the entire archive again and checks the gzip trailer, file contents and file list against the cache. `source_integrity.json` records counts and input hashes. This takes several minutes.
- `make_report.py` uses these checks to update the aggregate PDF. It reopens the file and checks both pages before replacing the previous version.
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

## Development

`run.py` coordinates the two weeks and publishes the PDF. To change how the pipeline handles a specific step, start with the corresponding module.

| Responsibility | Source |
| --- | --- |
| Archive extraction and integrity checks | `src/archives.py`, `verify_archive.py` |
| Clinical input, visit matching and coverage | `src/clinical.py`, `src/linkage.py` |
| Participant splits, transforms and export checks | `src/partition.py`, `review.py` |
| MRI pairing, voxel decoding and slice display | `src/mri.py`, `src/preview.py` |
| Report content, publication and cleanup | `src/report_pages.py`, `src/run_files.py`, `make_report.py` |
| VS Code editor | `vscode-mri/extension.js`, `vscode-mri/volume.js`, `vscode-mri/viewer.html` |

Run the tests from the directory containing `run.py`. They use temporary data and leave the published report untouched. The extension tests use Node.js with its built-in test runner.

```powershell
python -m unittest discover -s tests -v
node --test vscode-mri/volume.test.js
```

Ruff and Prettier are optional development tools. Their settings live in `ruff.toml` and `.prettierrc`. With both tools installed, run `ruff check .`, `ruff format --check .` and `prettier --check src/*.html vscode-mri/*.js vscode-mri/*.html`.

If extraction stops unexpectedly, the pipeline keeps any existing cache directory without a completion marker untouched. Choose a new location with `--cache` or inspect the existing directory before retrying.

## References
- Official OASIS-2: https://sites.wustl.edu/oasisbrains/home/oasis-2/
- Documented OASIS-2 RAW folder layout: https://aramislab.paris.inria.fr/clinica/docs/public/latest/Converters/OASIS2TOBIDS/
- OASIS-2 research: Marcus et al., *Open Access Series of Imaging Studies: Longitudinal MRI Data in Nondemented and Demented Older Adults*, J Cogn Neurosci, 2010; DOI: 10.1162/jocn.2009.21407.
