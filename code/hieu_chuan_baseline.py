"""FAERS: compare the same 64%-trained baseline before/after sigmoid calibration.
Original 20% test case IDs and labels must agree with the saved baseline predictions.
No test labels are used to fit either model or calibrator. Original files are read-only.
"""
import argparse
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import calibration_curve


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def scores(y, p):
    return {'roc_auc': float(roc_auc_score(y,p)),
            'average_precision': float(average_precision_score(y,p)),
            'brier_score': float(brier_score_loss(y,p)),
            'mean_predicted_probability': float(np.mean(p))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--old-test', type=Path, default=Path('results/du_doan_test.csv'))
    parser.add_argument('--out', type=Path, default=Path('results/hieu_chuan_baseline'))
    a = parser.parse_args()
    for p in (a.input,a.old_test):
        if not p.is_file():
            raise SystemExit(f'KHONG TIM THAY FILE: {p}')
    cols = ['primaryid','caseid','caseversion','age_years','sex','n_unique_meds','fall_reported']
    df = pd.read_csv(a.input,usecols=cols,dtype={'primaryid':'string','caseid':'string','sex':'string'},low_memory=False)
    for c in ('age_years','n_unique_meds','fall_reported','caseversion'):
        df[c] = pd.to_numeric(df[c],errors='coerce')
    df = df[df.fall_reported.isin([0,1]) & df.caseid.notna()].copy()
    df = df.sort_values(['caseid','caseversion'],na_position='first').drop_duplicates('caseid',keep='last')
    df = df[df.age_years.isna() | df.age_years.between(65,115)].copy()
    df['sex'] = df.sex.fillna('UNKNOWN').astype(str).str.upper().str.strip()
    df.loc[~df.sex.isin(['F','M']),'sex'] = 'UNKNOWN'
    df = df.reset_index(drop=True)
    X = df[['age_years','sex','n_unique_meds']]
    y = df.fall_reported.astype(int).to_numpy()
    groups = df.caseid.to_numpy()
    if len(df)<100 or len(np.unique(y))!=2:
        raise SystemExit('Dataset khong du ho so hoac thieu lop.')
    train80, test = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
    old = pd.read_csv(a.old_test,dtype={'caseid':str})
    required = ['caseid','y_true','prob_fall_reported']
    if not set(required).issubset(old.columns) or old[required].isna().any().any() or old.caseid.duplicated().any():
        raise SystemExit('File du doan cu thieu cot/gia tri hoac trung caseid.')
    if set(old.caseid)!=set(groups[test]) or len(old)!=len(test):
        raise SystemExit('STOP: Test caseid khong khop baseline cu. Kiem tra file FAERS goc; chua huan luyen.')
    old = old.set_index('caseid').loc[groups[test]]
    if not np.array_equal(pd.to_numeric(old.y_true).to_numpy(),y[test]):
        raise SystemExit('STOP: Nhan test khong khop baseline cu.')
    p_old = pd.to_numeric(old.prob_fall_reported).to_numpy(dtype=float)
    if not np.isfinite(p_old).all() or not ((p_old>=0)&(p_old<=1)).all():
        raise SystemExit('Xac suat cu khong hop le.')
    tr_local, val_local = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=43).split(X.iloc[train80],y[train80],groups[train80]))
    train, val = train80[tr_local],train80[val_local]
    assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
    if any(len(np.unique(y[idx]))!=2 for idx in (train,val,test)):
        raise SystemExit('Thieu lop trong train/validation/test.')
    print(f'Test cu da khop: {len(test):,} caseid, FALL={y[test].sum():,}',flush=True)
    print(f'Train={len(train):,} | Validation={len(val):,} | Test={len(test):,}',flush=True)
    pre = ColumnTransformer([
        ('numeric',Pipeline([('missing',SimpleImputer(strategy='median')),('scale',StandardScaler())]),['age_years','n_unique_meds']),
        ('categorical',OneHotEncoder(handle_unknown='ignore'),['sex'])])
    model = Pipeline([('prep',pre),('clf',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))])
    model.fit(X.iloc[train],y[train])
    # Fit an ordinary unweighted sigmoid to held-out validation decision scores only.
    val_score = model.decision_function(X.iloc[val]).reshape(-1,1)
    calibrator = LogisticRegression(C=1e6,max_iter=1000,random_state=42)
    calibrator.fit(val_score,y[val])
    p_raw = model.predict_proba(X.iloc[test])[:,1]
    p_cal = calibrator.predict_proba(model.decision_function(X.iloc[test]).reshape(-1,1))[:,1]
    result = {
        'input_file':a.input.name,'input_sha256':digest(a.input),'old_test_sha256':digest(a.old_test),
        'versions':{'sklearn':sklearn.__version__,'pandas':pd.__version__,'numpy':np.__version__},
        'test_caseids_and_labels_match_old':True,'outer_split_seed':42,'inner_split_seed':43,
        'n_total':len(df),'n_train':len(train),'n_validation':len(val),'n_test':len(test),
        'n_fall_test':int(y[test].sum()),'test_prevalence':float(y[test].mean()),
        'calibrator':{'method':'sigmoid logistic recalibration of decision score; fit only on validation, unweighted, C=1e6',
                      'intercept':float(calibrator.intercept_[0]),'slope':float(calibrator.coef_[0,0])},
        'original_baseline_80pct_train':scores(y[test],p_old),
        'new_baseline_64pct_train_before_calibration':scores(y[test],p_raw),
        'same_new_baseline_after_calibration':scores(y[test],p_cal),
        'interpretation':'Compare the two new-baseline rows to isolate calibration. The original 80% training row is context only. Test set previously inspected; internal exploratory evaluation, not external validation.'}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'metrics_hieu_chuan.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for name,p in [('du_doan_truoc_hieu_chuan.csv',p_raw),('du_doan_sau_hieu_chuan.csv',p_cal)]:
        pd.DataFrame({'caseid':groups[test],'y_true':y[test],'prob_fall_reported':p}).to_csv(a.out/name,index=False,encoding='utf-8-sig')
    split = np.full(len(df),'test',dtype=object); split[train]='train'; split[val]='validation'
    pd.DataFrame({'caseid':groups,'split':split}).to_csv(a.out/'split_manifest.csv',index=False,encoding='utf-8-sig')
    fig, axes = plt.subplots(1,2,figsize=(10,5))
    for ax, p, title in zip(axes,[p_raw,p_cal],['Before calibration','After calibration']):
        obs,pred = calibration_curve(y[test],p,n_bins=10,strategy='quantile')
        lim = max(.05,min(1.,1.1*max(obs.max(),pred.max())))
        ax.plot([0,lim],[0,lim],'--',label='Ideal')
        ax.plot(pred,obs,'o-',label='Test reports')
        ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Mean predicted probability',ylabel='Observed FALL fraction',title=title)
        ax.set_aspect('equal'); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('FAERS baseline: same model before and after calibration (axis scales differ)')
    fig.tight_layout(); fig.savefig(a.out/'so_sanh_hieu_chuan.png',dpi=180); plt.close(fig)
    print(json.dumps(result,indent=2,allow_nan=False)); print('HOAN THANH:',a.out.resolve())

if __name__=='__main__':
    main()
