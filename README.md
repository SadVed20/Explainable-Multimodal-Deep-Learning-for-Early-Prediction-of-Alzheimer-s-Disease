# Explainable Multimodal Deep Learning for Early Prediction of Alzheimer’s Disease

**OASIS-2 Part 1 · MRI and clinical data preparation · Weeks 1–2**

A participant returns for a scan two years after their first visit. If the first scan goes into training and the second into testing, a model could recognize the person. How much would that tell us about someone it has never seen?

This project keeps each person’s visits together. It matches structural MRI scans to clinical assessments, prepares the clinical features, and checks the split before any model sees the data.

![Training includes 57 participants and 147 visits, validation includes 12 and 31, and testing includes 13 and 31. No participant crosses splits.](aggregate_results/participant-splits.svg)

[Read the two-page report](OASIS2_Weeks_1_2_Report.pdf) · [Explore the aggregate results](aggregate_results/) · [Reproduce the run](Alzheimer%27s%20Disease_Week1_Week2/README.md)

## Results from OASIS-2 Part 1

All **209 MRI sessions** in Part 1 matched a clinical visit. The clinical table covers 373 visits in total. The pipeline keeps the 164 visits without a Part 1 scan in the audit records and excludes them from the paired feature matrices.

| Check | Result from 22 December 2026 |
| --- | --- |
| [Scan coverage](aggregate_results/week1/coverage_report.csv) | 771 standard acquisitions passed technical checks across 209 sessions |
| [Participant split](aggregate_results/week2/split_summary.csv) | 82 people with paired visits, split into training, validation and test sets |
| [Leakage checks](aggregate_results/week2/verification.json) | Zero shared participants and zero identical voxel arrays across splits |
| [Export verification](aggregate_results/export_checks.json) | Independent calculations reproduced all seven feature columns and the labels for 209 visits |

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

Double-click [RUN_WEEK1_WEEK2.bat](Alzheimer%27s%20Disease_Week1_Week2/RUN_WEEK1_WEEK2.bat) on Windows. The project runs both weeks, verifies the exports and archive, and opens the [updated PDF](OASIS2_Weeks_1_2_Report.pdf). A successful run replaces the report and removes earlier generated PDF and Markdown reports. Private data and audit records stay in place. See the [step-by-step guide](Alzheimer%27s%20Disease_Week1_Week2/README.md) for details. The extraction cache used about 26 GB in the recorded run. Open `outputs/latest_run.txt` to locate the latest successful run.

> [!IMPORTANT]
> Keep source files, participant records, feature matrices, generated viewers and MRI previews private. This repository includes the empty viewer templates, synthetic tests and aggregate results.

To inspect **all HDR/IMG pairs** after extraction, run `python show_hdr_img.py` from the project subdirectory. Open `outputs/hdr_img/index.html` to search by session or filename and compare each header with three slices of its image. The [viewer guide](Alzheimer%27s%20Disease_Week1_Week2/README.md#browse-all-hdr-and-img-pairs) covers the CSV, duplicates and file checks.

## From same-visit labels to early prediction

Of 48 participants with a paired baseline CDR of zero and follow-up, [eight later had a positive CDR](aggregate_results/week1/coverage_report.csv). Follow-up times varied. A future prediction study needs a defined time window and a way to handle participants whose follow-up ends before that window closes.

Before training, the remaining work includes confirming the clinical table’s provenance, reviewing flagged records and inspecting full MRI volumes. A subsequent experiment could compare clinical-only, MRI-only and combined models, repeat the analysis without MMSE, and examine which features and image regions influence predictions.

## Data credit

Data were provided in part by [OASIS-2 Longitudinal](https://sites.wustl.edu/oasisbrains/home/oasis-2/). Principal investigators D. Marcus, R. Buckner, J. Csernansky and J. Morris received support under P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910, P20 MH071616 and U24 RR021382.

Marcus DS, Fotenos AF, Csernansky JG, Morris JC, Buckner RL (2010). [Longitudinal MRI data in nondemented and demented older adults](https://doi.org/10.1162/jocn.2009.21407). *Journal of Cognitive Neuroscience*, 22(12), 2677–2684.
