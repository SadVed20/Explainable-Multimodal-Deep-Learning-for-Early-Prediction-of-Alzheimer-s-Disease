"""Patient-level splits and training-only clinical transformers."""
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .clinical import FEATURES, NUMERIC, CATEGORICAL


def partition(clinical, paired, out):
    eligible = paired.dropna(subset=['target']).copy()
    eligible['target']=eligible.target.astype(int)
    patients = eligible[['patient_id']].drop_duplicates().sort_values('patient_id').reset_index(drop=True)
    if len(patients)<7 or eligible.target.nunique()!=2:
        raise ValueError('Insufficient labeled paired participants or classes for three isolated splits.')
    # Deterministic candidate search uses labels for stratification only, not model selection.
    # No fitted feature statistics from validation/test influence transformations.
    counts = eligible.groupby(['patient_id','target']).size().unstack(fill_value=0).reindex(index=patients.patient_id,columns=[0,1],fill_value=0).to_numpy()
    best=None
    for a,b in GroupShuffleSplit(n_splits=128,test_size=.30,random_state=42).split(patients,groups=patients.patient_id):
        temp=patients.iloc[b]
        if len(temp)<2: continue
        for vi,ti in GroupShuffleSplit(n_splits=8,test_size=.5,random_state=42).split(temp,groups=temp.patient_id):
            parts=[a,b[vi],b[ti]]
            totals=np.array([counts[ix].sum(axis=0) for ix in parts])
            if (totals==0).any(): continue
            if eligible.loc[eligible.patient_id.isin(patients.iloc[a].patient_id),FEATURES].isna().all().any(): continue
            score=float(np.abs(totals/totals.sum(axis=0)-np.array([[.70],[.15],[.15]])).sum())
            if best is None or score<best[0]: best=(score,parts)
    if best is None:
        raise ValueError('No split with both classes and usable training features; add more data or inspect missing values.')
    names=['train','validation','test']
    mapping={pid:name for name,ix in zip(names,best[1]) for pid in patients.iloc[ix].patient_id}
    # Assign clinical-only or unlabeled patients without changing supervised partitions.
    remaining=sorted(set(clinical.patient_id)-set(mapping))
    rng=np.random.default_rng(42)
    for pid,name in zip(remaining,rng.choice(names,size=len(remaining),p=[.70,.15,.15])):
        mapping[pid]=str(name)
    master=clinical.assign(split=clinical.patient_id.map(mapping))
    linked=paired.assign(split=paired.patient_id.map(mapping))
    eligible=eligible.assign(split=eligible.patient_id.map(mapping))
    ids={name:set(master.loc[master.split==name,'patient_id']) for name in names}
    overlap={f'{a}_vs_{b}':len(ids[a]&ids[b]) for i,a in enumerate(names) for b in names[i+1:]}
    assert not any(overlap.values()) and set.union(*ids.values())==set(clinical.patient_id)
    assert master.groupby('patient_id').split.nunique().max()==1
    # Compare all QC-passed acquisitions separately in run.py; here check selected scans.
    assert linked.groupby('voxel_sha256').split.nunique().max()==1
    master.to_csv(out/'clinical_all_visits_with_split.csv',index=False)
    pd.DataFrame(sorted(mapping.items()),columns=['patient_id','split']).to_csv(out/'patient_split.csv',index=False)
    linked.to_csv(out/'paired_all_visits_with_split.csv',index=False)
    train=eligible[eligible.split=='train']
    transformer=ColumnTransformer([
        ('numeric',Pipeline([('imputer',SimpleImputer(strategy='median',add_indicator=True)),('scaler',StandardScaler())]),NUMERIC),
        ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CATEGORICAL)
    ])
    # pandas object + np.nan for sklearn; do not fit on held-out data.
    def inputs(frame): return frame[FEATURES].astype(object).where(frame[FEATURES].notna(),np.nan)
    transformer.fit(inputs(train))
    joblib.dump(transformer,out/'clinical_preprocessor.joblib')
    numeric_stats=transformer.named_transformers_['numeric'].named_steps['imputer'].statistics_
    expected=train[NUMERIC].median().to_numpy(dtype=float)
    np.testing.assert_allclose(numeric_stats,expected)
    category_stats=transformer.named_transformers_['categorical'].named_steps['imputer'].statistics_
    for c,v in zip(CATEGORICAL,category_stats): assert v in train[c].mode().tolist()
    pd.DataFrame({'feature':NUMERIC+CATEGORICAL,'training_impute_value':list(numeric_stats)+list(category_stats)}).to_csv(out/'training_imputer_statistics.csv',index=False)
    pd.DataFrame({'feature':transformer.get_feature_names_out()}).to_csv(out/'feature_names.csv',index=False)
    summary=[]; missing=[]
    for name in names:
        part=eligible[eligible.split==name].sort_values(['patient_id','visit_day','mri_id']).reset_index(drop=True)
        x=transformer.transform(inputs(part)); y=part.target.to_numpy(dtype=np.int64)
        assert np.isfinite(x).all() and len(x)==len(y)==len(part)
        part.to_csv(out/f'{name}.csv',index=False)
        np.save(out/f'X_{name}.npy',x.astype(np.float32)); np.save(out/f'y_{name}.npy',y)
        pd.DataFrame(x,columns=transformer.get_feature_names_out()).to_csv(out/f'X_{name}.csv',index=False)
        summary.append({'split':name,'all_patients':len(ids[name]),'all_clinical_visits':int((master.split==name).sum()),'paired_labeled_patients':part.patient_id.nunique(),'paired_labeled_visits':len(part),'class_0':int((y==0).sum()),'class_1':int((y==1).sum())})
        for feature in FEATURES:
            missing.append({'split':name,'feature':feature,'missing_before':int(part[feature].isna().sum())})
    pd.DataFrame(summary).to_csv(out/'split_summary.csv',index=False)
    pd.DataFrame(missing).to_csv(out/'missing_by_split.csv',index=False)
    return mapping,summary,overlap
