# Explainable Multimodal Deep Learning for Early Prediction of Alzheimer’s Disease

**Phase 1 · OASIS-2 Part 1 · Weeks 1–3**

Each row in the final dataset links one clinical visit to one normalized 3D MRI. The same patient can have several visits, all in the same split.

[Read the combined report](OASIS2_Weeks_1_2_3_Report.pdf) · [Run all three weeks](RUN_PROJECT.bat) · [Project guide](Alzheimer%27s%20Disease_Week1_Week2/README.md)

## Run the project

Double-click **RUN_PROJECT.bat** at the repository root. From PowerShell, use `.\RUN_PROJECT.bat --no-open` to keep the PDF closed. A fresh checkout needs Python 3.11 or later, the authorized Part 1 archive and the matching clinical table. See [input setup](#run-with-oasis-2).

| Stage | What it does | Output used by the next stage |
| --- | --- | --- |
| Week 1 | Checks raw acquisitions and matches both patient and session IDs | One selected scan per paired visit |
| Week 2 | Splits by patient and fits clinical preprocessing on training visits | Feature matrices, same-visit CDR labels and patient assignments |
| Week 3 | Reorients and normalizes the selected scans and checks for overlap | 96 × 96 × 96 RAS+ images with training-only augmentation available on demand |

The [combined runner](Alzheimer%27s%20Disease_Week1_Week2/run_project.py) rechecks the published clinical run and reuses verified images. The final CSV points to the image files, so the project needs only one copy of each normalized MRI. To replace a clinical run after changing inputs, use `.\RUN_PROJECT.bat --rebuild`.

Under `Alzheimer's Disease_Week1_Week2/outputs/final/`, open `multimodal_manifest.csv` for the linked visits and `verification.json` for the checks. The `week2_row` column is the zero-based index in that split's feature and label arrays. Use only the feature columns listed in `clinical.features` as clinical predictors. Keep the CSV, JSON, scans and previews private.

![Training includes 57 participants and 147 visits, validation includes 12 and 31, and testing includes 13 and 31. No participant crosses splits.](aggregate_results/participant-splits.svg)

Use [VIEW_WEEK3.bat](Alzheimer%27s%20Disease_Week1_Week2/VIEW_WEEK3.bat) to browse the processed volumes after running the project.

## Results from OASIS-2 Part 1

All **209 MRI sessions** in Part 1 matched a clinical visit. The clinical table covers 373 visits in total. The pipeline keeps the 164 visits without a Part 1 scan in the audit records and excludes them from the paired feature matrices.

| Check | Verified Part 1 results |
| --- | --- |
| [Scan coverage](aggregate_results/week1/coverage_report.csv) | 771 standard acquisitions passed technical checks across 209 sessions |
| [Participant split](aggregate_results/week2/split_summary.csv) | 82 people with paired visits, split into training, validation and test sets |
| [Leakage checks](aggregate_results/week2/verification.json) | Zero shared participants and zero identical voxel arrays across splits |
| [Export verification](aggregate_results/export_checks.json) | Independent calculations reproduced all seven feature columns and the labels for 209 visits |
| [Combined dataset](OASIS2_Weeks_1_2_3_Report.pdf) | 209 clinical rows linked to 209 normalized MRI files, with zero exclusions during MRI preprocessing |

The [repeat run](aggregate_results/TEST_RESULTS.txt) reproduced the 20 December results. All 1,849 extracted files matched the original archive byte for byte.

**Research scope.** The current label compares a Clinical Dementia Rating (CDR) of zero with a positive score at the **same visit**. Early prediction is the longer-term research question. This release contains no trained model, diagnostic tool or estimate of future Alzheimer’s risk.

## Follow a visit through the code

1. **Check the scan.** [The MRI reader](Alzheimer%27s%20Disease_Week1_Week2/src/mri.py) checks dimensions, spacing, data type and voxel values. When several acquisitions pass, [the pipeline](Alzheimer%27s%20Disease_Week1_Week2/run.py) selects the first by filename.
2. **Match the visit.** [Clinical processing](Alzheimer%27s%20Disease_Week1_Week2/src/clinical.py) validates the participant and MRI session IDs. Both must match. A participant’s longitudinal group can reflect later visits, so it stays out of the predictors and never supplies the visit label.
3. **Split by person.** [The partitioner](Alzheimer%27s%20Disease_Week1_Week2/src/partition.py) uses seed `42` and aims for a 70/15/15 split. It fits imputation, scaling and encoding on training rows alone.
4. **Verify the export.** [The review script](Alzheimer%27s%20Disease_Week1_Week2/review.py) rebuilds the features from training statistics and checks their alignment with the labels and scan paths. The matrices contain clinical features. Each corresponding manifest points to the raw MRI on disk.

The five clinical inputs are age, years of education, socioeconomic status (SES), Mini-Mental State Examination (MMSE) score and sex. In this run, a missing-SES indicator and one-hot encoding of sex brought the total to [seven columns](aggregate_results/week2/feature_names.csv).

## Try it without downloading scans

The tests create small synthetic volumes and clinical records in temporary folders. One test deliberately changes an exported value to check that the reviewer detects it.

Use Python 3.12 or the [tested Python 3.14 environment](aggregate_results/TEST_RESULTS.txt). In Windows PowerShell, run the following commands.

```powershell
git clone https://github.com/SadVed20/Explainable-Multimodal-Deep-Learning-for-Early-Prediction-of-Alzheimer-s-Disease.git oasis2
cd "oasis2/Alzheimer's Disease_Week1_Week2"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On macOS or Linux, use `python3` to create the environment and `.venv/bin/python` for the last two commands.

## Run with OASIS-2

Obtain authorized access through [OASIS-2](https://sites.wustl.edu/oasisbrains/home/oasis-2/). From the same project subdirectory, place the Part 1 archive and **one** longitudinal clinical table under `data/input/`. The official XLS or XLSX demographics sheet can replace the CSV.

```text
data/input/
├── OAS2_RAW_PART1.tar.gz
└── oasis_longitudinal.csv
```

Run [RUN_PROJECT.bat](RUN_PROJECT.bat) from the repository root. The first run checks the extracted files against the archive. The extraction cache used about 26 GB in the recorded run. Open `outputs/latest_run.txt` in the project subdirectory to locate the clinical run. The individual weekly launchers remain available for separate checks.

> [!IMPORTANT]
> Keep source files, participant records, feature matrices, generated viewers and MRI previews private. This repository includes the empty viewer templates, synthetic tests and aggregate results.

To inspect **all HDR/IMG pairs** after extraction, run `python show_hdr_img.py` from the project subdirectory. Open `outputs/hdr_img/index.html` to search by session or filename and compare each header with three slices of its image. The [viewer guide](Alzheimer%27s%20Disease_Week1_Week2/README.md#browse-all-hdr-and-img-pairs) covers the CSV, duplicates and file checks.

## From same-visit labels to early prediction

Of 48 participants with a paired baseline CDR of zero and follow-up, [eight later had a positive CDR](aggregate_results/week1/coverage_report.csv). Follow-up times varied. A future prediction study needs a defined time window and a way to handle participants whose follow-up ends before that window closes.

Before training, the remaining work includes confirming the clinical table’s provenance, reviewing flagged records and inspecting full MRI volumes. A subsequent experiment could compare clinical-only, MRI-only and combined models, repeat the analysis without MMSE, and examine which features and image regions influence predictions.

## Data credit

Data were provided in part by [OASIS-2 Longitudinal](https://sites.wustl.edu/oasisbrains/home/oasis-2/). Principal investigators D. Marcus, R. Buckner, J. Csernansky and J. Morris received support under P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616 and U24 RR021382.

Marcus DS, Fotenos AF, Csernansky JG, Morris JC, Buckner RL (2010). [Longitudinal MRI data in nondemented and demented older adults](https://doi.org/10.1162/jocn.2009.21407). *Journal of Cognitive Neuroscience*, 22(12), 2677–2684.
