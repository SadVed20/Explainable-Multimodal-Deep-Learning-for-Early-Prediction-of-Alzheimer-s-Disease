"""Clinical inventory, conservative cleaning, and longitudinal coverage."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ['patient_id','mri_id']
ALIASES = {'subjectid':'patient_id','patientid':'patient_id','mriid':'mri_id','mrid':'mri_id','visit':'visit','mrdelay':'visit_day','group':'group','mf':'sex','sex':'sex','gender':'sex','hand':'hand','handedness':'hand','age':'age','educ':'education','education':'education','ses':'ses','mmse':'mmse','cdr':'cdr','etiv':'etiv','nwbv':'nwbv','asf':'asf'}
NUMERIC = ['age','education','ses','mmse']
CATEGORICAL = ['sex']
FEATURES = NUMERIC + CATEGORICAL
RANGES = {'age':(60,110), 'education':(0,30), 'ses':(1,5), 'mmse':(0,30), 'cdr':(0,3), 'visit':(1,100), 'visit_day':(0,36525), 'etiv':(0,10000), 'nwbv':(0,1), 'asf':(0,10)}


def read_clinical(roots):
    candidates = []
    for root in roots:
        for path in root.rglob('*'):
            if not path.is_file() or path.suffix.lower() not in ('.csv','.xls','.xlsx'):
                continue
            try:
                if path.suffix.lower() == '.csv':
                    tables = [pd.read_csv(path, dtype=str, encoding='utf-8-sig')]
                else:
                    tables = pd.read_excel(path, sheet_name=None, dtype=str).values()
                for df in tables:
                    df = df.rename(columns=lambda c: ALIASES.get(re.sub(r'[^a-z0-9]','',str(c).lower()), str(c)))
                    if set(KEYS + ['cdr','visit_day','visit']).issubset(df.columns):
                        # Exclude unrelated cross-sectional tables by requiring OAS2 MRI IDs.
                        if df['mri_id'].astype(str).str.strip().str.upper().str.match(r'OAS2_\d+_MR\d+$').any():
                            candidates.append((path,df))
            except (ValueError, UnicodeError, pd.errors.ParserError, ImportError) as exc:
                print(f'Skipped spreadsheet {path.name}: {exc}')
    if not candidates:
        raise ValueError('No OASIS-2 clinical table found. Put official longitudinal demographics XLS/XLSX or oasis_longitudinal.csv into data/input.')
    official = [(p,d) for p,d in candidates if 'demographic' in p.name.lower()]
    chosen = official or candidates
    if len(chosen) != 1:
        raise ValueError('Multiple clinical tables found; keep only one longitudinal spreadsheet: '+', '.join(str(p) for p,d in chosen))
    p, df = chosen[0]
    if df.columns.duplicated().any():
        raise ValueError('Duplicate clinical column names after normalization')
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f'Clinical table missing required features: {sorted(missing)}')
    print('Clinical table:', p, flush=True)
    return p, df


def clean(df):
    df = df.copy()
    df['source_row'] = np.arange(len(df))+2
    for k in KEYS:
        df[k] = df[k].astype('string').str.strip().str.upper()
    valid = (df.patient_id.str.fullmatch(r'OAS2_\d+').fillna(False) & df.mri_id.str.fullmatch(r'OAS2_\d+_MR\d+').fillna(False) & (df.mri_id.str.replace(r'_MR\d+$','',regex=True)==df.patient_id).fillna(False))
    rejected = df.loc[~valid].assign(reason='Invalid or inconsistent subject/session ID')
    df = df.loc[valid].copy()
    exact = df.drop(columns='source_row').duplicated()
    rejected = pd.concat([rejected,df.loc[exact].assign(reason='Exact duplicate clinical row')],ignore_index=True)
    df = df.loc[~exact].copy()
    conflicts = df.duplicated(KEYS,keep=False)
    rejected = pd.concat([rejected,df.loc[conflicts].assign(reason='Conflicting duplicate session records')],ignore_index=True)
    df = df.loc[~conflicts].copy()
    audit = []
    for c,(lo,hi) in RANGES.items():
        if c not in df: continue
        raw = df[c].copy()
        n = pd.to_numeric(raw,errors='coerce').astype(float)
        ok = n.between(lo,hi)
        if c=='cdr': ok &= n.isin([0,.5,1,2,3])
        if c in ('visit','visit_day','ses','mmse'): ok &= n.mod(1).eq(0)
        if c in ('etiv','nwbv','asf'): ok &= n.gt(0)
        df[c] = n.where(ok)
        audit.append({'variable':c,'source_missing':int(raw.isna().sum()),'invalid_to_missing':int((raw.notna() & ~ok).sum()),'unit_or_rule':f'{lo} to {hi}; source units retained'})
    for c,mapping in [('sex',{'M':'M','MALE':'M','F':'F','FEMALE':'F'}),('hand',{'R':'R','RIGHT':'R','L':'L','LEFT':'L'})]:
        if c not in df: continue
        raw = df[c].copy()
        df[c] = raw.astype('string').str.strip().str.upper().map(mapping)
        audit.append({'variable':c,'source_missing':int(raw.isna().sum()),'invalid_to_missing':int((raw.notna() & df[c].isna()).sum()),'unit_or_rule':str(mapping)})
    if 'group' in df:
        df['group'] = df['group'].astype('string').str.strip().str.lower().map({'nondemented':'Nondemented','non-demented':'Nondemented','demented':'Demented','converted':'Converted'})
    # Session name MR number must agree with clinical visit number.
    # OASIS visit numbers can differ from MR session number (e.g. missing scans),
    # so report differences instead of dropping a confirmed exact session match.
    df['session_number'] = pd.to_numeric(df.mri_id.str.extract(r'_MR(\d+)$')[0])
    df['visit_number_differs'] = df.visit.notna() & df.visit.ne(df.session_number)
    df['stage'] = df.cdr.map({0:'No dementia',.5:'Very mild impairment',1:'Mild dementia',2:'Moderate dementia',3:'Severe dementia'})
    df['target'] = df.cdr.map(lambda x: int(x>0) if pd.notna(x) else np.nan)
    df = df.sort_values(['patient_id','visit_day','mri_id']).reset_index(drop=True)
    return df,rejected,pd.DataFrame(audit)


def trajectories(clinical, paired):
    rows=[]
    paired_ids=set(paired.mri_id)
    for patient, group in clinical.groupby('patient_id'):
        timed=group.dropna(subset=['visit_day']).sort_values('visit_day')
        labeled=timed.dropna(subset=['target'])
        p=timed[timed.mri_id.isin(paired_ids)]
        duplicate_days=timed.visit_day.duplicated().any()
        baseline=labeled.iloc[0] if len(labeled) else None
        later=labeled[labeled.visit_day>baseline.visit_day] if baseline is not None else labeled
        baseline_zero=baseline is not None and baseline.target==0 and baseline.visit_day==0 and not duplicate_days
        future=later[later.target==1] if baseline_zero else later.iloc[:0]
        outcome='not eligible'
        if baseline_zero and len(later): outcome='observed conversion' if len(future) else 'no conversion observed (censoring possible)'
        rows.append({'patient_id':patient,'clinical_visits':len(group),'dated_visits':timed.visit_day.nunique(),'paired_dated_visits':p.visit_day.nunique(),'labeled_dated_visits':labeled.visit_day.nunique(),'followup_days':float(timed.visit_day.max()-timed.visit_day.min()) if len(timed) else None,'duplicate_visit_days':bool(duplicate_days),'baseline_mri_id':baseline.mri_id if baseline is not None else None,'baseline_paired':bool(baseline is not None and baseline.mri_id in paired_ids),'baseline_zero':bool(baseline_zero),'outcome_observed':outcome,'first_positive_visit_day':float(future.visit_day.min()) if len(future) else None})
    return pd.DataFrame(rows)
