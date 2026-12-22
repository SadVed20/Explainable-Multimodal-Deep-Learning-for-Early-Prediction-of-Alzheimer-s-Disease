"""Run both internship weeks, producing auditable local outputs."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import traceback
import pandas as pd
from src.archives import prepare
from src.clinical import read_clinical, clean, trajectories, KEYS, FEATURES
from src.mri import inventory
from src.partition import partition

BASE=Path(__file__).resolve().parent


def resolve_archive(input_dir, archive_path=None):
    """Resolve exactly one Part 1 archive without scanning unrelated downloads."""
    archives = [p for p in input_dir.rglob('*') if p.is_file() and
                p.name.lower().endswith(('.tar.gz', '.tgz', '.tar', '.zip', '.rar', '.7z'))]
    pointer = input_dir / 'archive_path.txt'
    if archive_path is None and pointer.is_file():
        archive_path = input_dir / pointer.read_text(encoding='utf-8-sig').strip()
    if archive_path is not None:
        archives.append(archive_path)
    paths = {p.resolve() for p in archives}
    if len(paths) != 1 or next(iter(paths)).name.lower() != 'oas2_raw_part1.tar.gz':
        raise ValueError('Provide exactly one OAS2_RAW_PART1.tar.gz in the input folder or via --archive. Remove other archives from the input folder.')
    path = paths.pop()
    if not path.is_file():
        raise FileNotFoundError(f'Part 1 archive not found at {path}. Check --archive or archive_path.txt.')
    if any(p.is_dir() and p.name.upper().startswith('OAS2_') for p in input_dir.rglob('*')):
        raise ValueError('Keep extracted MRI folders outside the input directory.')
    return path


def execute(input_dir, output_dir, cache, synthetic=False, archive_path=None):
    run_dir=output_dir/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    w1=run_dir/'week1'; w2=run_dir/'week2'
    w1.mkdir(parents=True); w2.mkdir()
    (output_dir/'latest_run.txt').write_text(str(run_dir.resolve()),encoding='utf-8')
    status={'dataset_mode':'SYNTHETIC TEST ONLY' if synthetic else 'USER-SUPPLIED DATA (provenance requires user verification)','dataset_scope':'PART 1 ONLY; partial OASIS-2 coverage expected','week1':'NOT COMPLETED','week2':'NOT COMPLETED'}
    def save_status(): (run_dir/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    save_status()
    try:
        print('\nWEEK 1: inventory and linkage',flush=True)
        archive_path=resolve_archive(input_dir,archive_path)
        source,raw=read_clinical([input_dir])
        status.update(archive=str(archive_path), archive_bytes=archive_path.stat().st_size,
                      clinical_table=str(source.resolve()))
        save_status()
        raw.to_csv(w1/'clinical_source_inventory.csv',index=False)
        clinical,rejected,audit=clean(raw)
        if clinical.empty: raise ValueError('No valid clinical identifiers remain.')
        clinical.to_csv(w1/'clinical_inventory.csv',index=False)
        rejected.to_csv(w1/'rejected_clinical_records.csv',index=False)
        audit.to_csv(w2/'cleaning_audit.csv',index=False)
        roots=prepare(input_dir,cache,archive_path)
        scans=pd.DataFrame(inventory(roots))
        if scans.empty: raise ValueError('No OAS2_####_MR# folders found. Check extraction and input directory.')
        scans.to_csv(w1/'mri_inventory.csv',index=False)
        scans[scans.qc=='FAIL'].to_csv(w1/'mri_errors.csv',index=False)
        passed=scans[scans.qc=='PASS'].copy()
        if passed.empty: raise ValueError('No MRI acquisitions passed technical QC. See mri_errors.csv.')
        duplicates=passed[passed.voxel_sha256.duplicated(keep=False)].copy()
        duplicates.to_csv(w1/'duplicate_voxels.csv',index=False)
        if (passed.groupby('voxel_sha256').patient_id.nunique()>1).any():
            raise ValueError('Identical voxel payload assigned to different patient IDs. Resolve duplicate_voxels.csv before continuing.')
        # Repeated acquisitions are inventoried; choose first technically valid MPR by name.
        selected=passed.sort_values(['acquisition','mri_path']).drop_duplicates(KEYS)
        merged=clinical.merge(selected,on=KEYS,how='outer',indicator=True,validate='one_to_one')
        paired=merged[merged._merge=='both'].drop(columns='_merge').copy()
        merged[merged._merge!='both'].to_csv(w1/'unmatched_records.csv',index=False)
        paired.to_csv(w1/'paired_dataset.csv',index=False)
        if paired.empty: raise ValueError('No matched clinical and MRI visits. Check MRI IDs and clinical source.')
        t=trajectories(clinical,paired); t.to_csv(w1/'longitudinal_coverage.csv',index=False)
        counts={
            'clinical_source_rows':len(raw),'clinical_accepted_visits':len(clinical),'clinical_patients':clinical.patient_id.nunique(),
            'mri_sessions_found':scans.mri_id.nunique(),'mri_patients_found':scans.patient_id.nunique(),'mri_acquisitions_passed':len(passed),'mri_entries_failed':int((scans.qc=='FAIL').sum()),
            'paired_patients':paired.patient_id.nunique(),'paired_visits':len(paired),
            'clinical_patients_without_paired_mri':clinical.patient_id.nunique()-paired.patient_id.nunique(),
            'clinical_visits_without_paired_mri':len(clinical)-len(paired),
            'paired_patient_percent_of_clinical':round(100*paired.patient_id.nunique()/clinical.patient_id.nunique(),2),
            'paired_visit_percent_of_clinical':round(100*len(paired)/len(clinical),2),
            'clinical_longitudinal_patients':int((t.dated_visits>=2).sum()),'paired_longitudinal_patients':int((t.paired_dated_visits>=2).sum()),
            'paired_labeled_visits':int(paired.target.notna().sum()),'paired_missing_relative_time':int(paired.visit_day.isna().sum()),
            'baseline_zero_with_paired_mri_and_followup':int((t.baseline_zero & t.baseline_paired & (t.labeled_dated_visits>=2)).sum()),
            'observed_converters_with_paired_baseline':int((t.baseline_paired & t.outcome_observed.eq('observed conversion')).sum())}
        pd.DataFrame([counts]).to_csv(w1/'coverage_report.csv',index=False)
        paired.groupby('stage',dropna=False).agg(visits=('mri_id','size'),patients=('patient_id','nunique')).to_csv(w1/'stage_distribution.csv')
        full=counts['clinical_patients']==150 and counts['clinical_accepted_visits']==373 and counts['paired_visits']==373
        status['week1']='AUTOMATED CHECKS PASSED - '+('published counts matched (verify provenance)' if full else 'Part 1 subset; partial coverage expected')
        status['manual_review_required']='Verify clinical source/data-use permission, review unmatched and rejected records, and visually review selected scans. Technical QC is not clinical QC.'
        save_status()
        (w1/'WEEK1_REPORT.md').write_text('# Week 01 - Dataset inventory and linkage\n\n'+status['dataset_mode']+'\n\nScope: OAS2_RAW_PART1.tar.gz only.\n\nClinical source: '+str(source)+'\n\n'+'\n'.join(f'- {k}: {v}' for k,v in counts.items())+'\n\n**Coverage:** '+('Published counts matched (150 participants, 373 sessions).' if full else 'Part 1 subset only; the published 150 participants and 373 sessions describe the full OASIS-2 release, not the expected Part 1 count. Part 2 is not required for this subset workflow. Clinical-only records are expected; inspect unmatched records for other linkage or QC issues.')+'\n\n**Task selection:** Primary task is contemporaneous CDR-based binary dementia-status classification (0 vs >0), not etiological AD diagnosis. CDR severity levels are preserved; Converted group is not a visit label. Observed transitions are descriptive only; unknown follow-up is not a negative. No fixed-horizon progression model is claimed. Relative MR Delay days are retained; calendar visit dates are not available in the usual OASIS-2 table. Linkage uses exact subject + session IDs. First technically valid RAW acquisition selected; visual QC remains mandatory before model training.\n',encoding='utf-8')
        print(pd.Series(counts).to_string(),flush=True)
        print('\nWEEK 2: patient-disjoint partitions and training-only preprocessing',flush=True)
        mapping,summary,overlap=partition(clinical,paired,w2)
        scan_splits=passed.assign(split=passed.patient_id.map(mapping))
        scan_splits.to_csv(w2/'mri_acquisitions_with_split.csv',index=False)
        assert scan_splits.dropna(subset=['split']).groupby('voxel_sha256').split.nunique().max()==1
        proof={'patient_overlap':overlap,'all_clinical_patients_assigned':True,'all_visits_same_patient_split':True,'exact_voxel_duplicate_cross_split':False,'imputer_statistics_verified_against_training':True,'features':FEATURES,'target':'CDR > 0 (CDR=0 is negative; missing CDR excluded)','split_seed':42,'split_ratio':'approximately 70/15/15 by paired labeled patient; remaining clinical patients assigned separately','partitions':summary}
        (w2/'verification.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
        (w2/'WEEK2_REPORT.md').write_text('# Week 02 - Cleaning and patient-disjoint preprocessing\n\n'+status['dataset_mode']+'\n\nClinical units retained (age and education years, SES ordinal, MMSE 0-30); invalid entries converted to missing; sex standardized. See cleaning_audit.csv. No imputation of target, IDs or visit timing.\n\nSplits are selected on paired labeled patients; remaining clinical patients are assigned separately with the same seed. All accepted visits of each patient remain together, including unpaired visits. Supervised matrices contain only paired labeled visits. Training-only median and most-frequent imputation, scaling and encoding fitted on training rows. Features: '+', '.join(FEATURES)+'. CDR, Group, identifiers, relative timing and MRI-derived measurements excluded from predictors. MMSE can overlap clinical assessment; compare with/without it in later model evaluation.\n\nPatient overlap: '+str(overlap)+'\n\nExact voxel duplicates across partitions: none. Full clinical and visual review still required. No deep learning training or accuracy claims in weeks 1-2.\n',encoding='utf-8')
        status['week2']='AUTOMATED CHECKS PASSED'; save_status()
        print('\nBoth automated stages passed. Review reports before claiming internship completion.\n',run_dir,flush=True)
        return run_dir
    except Exception as e:
        status['error']=str(e); save_status()
        (run_dir/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=BASE/'data/input')
    parser.add_argument('--archive',type=Path,help='Location of OAS2_RAW_PART1.tar.gz outside the clinical input folder')
    parser.add_argument('--output',type=Path,default=BASE/'outputs')
    parser.add_argument('--cache',type=Path,default=BASE/'data/extracted_cache')
    args=parser.parse_args()
    try: execute(args.input.resolve(),args.output.resolve(),args.cache.resolve(),archive_path=args.archive)
    except Exception as exc:
        print(f'ERROR: {exc}',flush=True)
        raise SystemExit(1)
