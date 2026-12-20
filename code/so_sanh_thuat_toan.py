"""Exploratory fixed-configuration comparison; train/validation only, no test evaluation."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
import sklearn, xgboost, time
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

KEY = ['primaryid','caseid']
BASE = ['age_years','sex','n_unique_meds']
G = 'gerabs_2018_total'
D = 'ddi_documented_pair_count_full_mapping'
RAW = KEY + ['caseversion','fall_reported'] + BASE

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gerabs',default='results/gerabs/05_ML_GHEP_GerABS_2018.csv')
    p.add_argument('--ddi',default='results/ddi/05_ML_GHEP_DDI.csv')
    p.add_argument('--gerabs-meta',default='results/gerabs/07_THONG_KE.json')
    p.add_argument('--ddi-meta',default='results/ddi/07_THONG_KE.json')
    p.add_argument('--split',default='results/hieu_chuan_baseline/split_manifest.csv')
    p.add_argument('--out',default='results/so_sanh_thuat_toan')
    a=p.parse_args()
    a.evaluate_test=False
    gm=json.loads(Path(a.gerabs_meta).read_text(encoding='utf-8-sig'))
    dm=json.loads(Path(a.ddi_meta).read_text(encoding='utf-8-sig'))
    snapshot=gm.get('rxnorm_snapshot_sha256')
    if not snapshot or snapshot!=dm.get('rxnorm_snapshot_sha256'):
        raise ValueError('GerABS va DDInter khong cung snapshot RxNorm.')
    if 'DDInter' not in dm.get('source',''):
        raise ValueError('Can dung DDInter, khong phai DrugBank.')
    dtype={k:'string' for k in KEY+['sex']}
    g=pd.read_csv(a.gerabs,usecols=RAW+[G,'gerabs_status'],dtype=dtype)
    d=pd.read_csv(a.ddi,usecols=RAW+[D,'ddi_status'],dtype=dtype)
    if g[KEY].isna().any().any() or d[KEY].isna().any().any() or g.duplicated(KEY).any() or d.duplicated(KEY).any():
        raise ValueError('ID thieu hoac trung.')
    df=g.merge(d,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_ddi'))
    if not df['_merge'].eq('both').all(): raise ValueError('Hai file khong cung danh sach ho so.')
    for c in RAW[2:]:
        x,y=df[c],df[c+'_ddi']
        if not ((x.eq(y)).fillna(False)|(x.isna()&y.isna())).all():
            raise ValueError('Du lieu goc khong khop: '+c)
    df=df[RAW+[G,D,'gerabs_status','ddi_status']].copy()
    for c in ['age_years','n_unique_meds','fall_reported','caseversion',G,D]: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df[df.fall_reported.isin([0,1])&df.caseid.notna()]
    df=df.sort_values(['caseid','caseversion'],na_position='first').drop_duplicates('caseid',keep='last')
    df=df[df.age_years.isna()|df.age_years.between(65,115)].copy()
    df['sex']=df.sex.fillna('UNKNOWN').str.upper().str.strip().where(lambda x:x.isin(['F','M']),'UNKNOWN')
    split=pd.read_csv(a.split,dtype={'caseid':'string'})
    if split.caseid.duplicated().any() or not split.split.isin(['train','validation','test']).all(): raise ValueError('Split manifest invalid')
    df=df.merge(split,on='caseid',how='outer',indicator=True,validate='one_to_one')
    if not df['_merge'].eq('both').all(): raise ValueError('Khong khop split manifest.')
    if not a.evaluate_test: df=df[df.split.ne('test')].copy()
    df['eligible']=df[G].notna()&df[D].notna()&df.gerabs_status.eq('FULLY_MAPPED_TO_ACB_SCALE')&df.ddi_status.eq('ALL_COMPONENTS_MATCHED_TO_DOWNLOAD')
    if (df.loc[df.eligible,[G,D]]<0).any().any(): raise ValueError('Diem am khong hop le.')
    cohort=[]
    for s,ds in df.groupby('split'):
        for label,sub in [('all',ds),('included',ds[ds.eligible]),('excluded',ds[~ds.eligible])]:
            cohort.append(dict(split=s,group=label,n=len(sub),fall_n=int(sub.fall_reported.sum()),fall_rate=float(sub.fall_reported.mean()) if len(sub) else None))
    tr=df[df.split.eq('train')&df.eligible]; va=df[df.split.eq('validation')&df.eligible]
    te=df[df.split.eq('test')&df.eligible] if a.evaluate_test else None
    for part in [tr,va]+([te] if a.evaluate_test else []):
        if part.fall_reported.nunique()!=2: raise ValueError('Tap du lieu thieu mot lop.')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    settings={
        'LR':dict(max_iter=1000,class_weight='balanced',random_state=42),
        'RF':dict(n_estimators=100,max_depth=8,min_samples_leaf=30,class_weight='balanced',random_state=42,n_jobs=4),
        'XGB':dict(n_estimators=150,max_depth=3,learning_rate=0.05,min_child_weight=10,subsample=0.9,colsample_bytree=1.0,random_state=42,n_jobs=4,tree_method='hist',eval_metric='logloss')}
    for cohort_name,trn,val,variants in [('full_baseline',df[df.split.eq('train')],df[df.split.eq('validation')],[('M0',[])]),('common_complete',tr,va,[('M0',[]),('M1',[G]),('M2',[D]),('M3',[G,D])])]:
        for name,extra in variants:
            nums=['age_years','n_unique_meds']+extra; feat=nums+['sex']
            y=trn.fall_reported.astype(int); vy=val.fall_reported.astype(int)
            for algo,cls in [('LR',LogisticRegression),('RF',RandomForestClassifier),('XGB',XGBClassifier)]:
                start=time.monotonic()
                numpre=make_pipeline(SimpleImputer(strategy='median'),StandardScaler()) if algo=='LR' else SimpleImputer(strategy='median')
                pre=ColumnTransformer([('num',numpre,nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['sex'])])
                model=make_pipeline(pre,cls(**settings[algo]))
                kwargs={'xgbclassifier__sample_weight':compute_sample_weight('balanced',y)} if algo=='XGB' else {}
                model.fit(trn[feat],y,**kwargs)
                pr=model.predict_proba(val[feat])[:,1]
                row=dict(cohort=cohort_name,features=name,algorithm=algo,n_train=len(y),n_validation=len(vy),fall_validation=int(vy.sum()),roc_auc=roc_auc_score(vy,pr),average_precision=average_precision_score(vy,pr),brier_raw=brier_score_loss(vy,pr),mean_probability=float(pr.mean()),seconds=round(time.monotonic()-start,2))
                rows.append(row); print(row,flush=True)
                pd.DataFrame(rows).to_csv(out/'validation_metrics.csv',index=False,encoding='utf-8-sig')
    meta={'snapshot_sha256':snapshot,'input_hashes':{k:sha(getattr(a,k)) for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split']},'test_evaluated':False,'cohort':cohort,'settings':settings,'versions':{'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'pandas':pd.__version__,'numpy':np.__version__},'note':'Fixed configurations exploratory; no hyperparameter tuning. All algorithms balanced class weighting, XGB equivalent balanced sample weights. Raw probabilities uncalibrated. Full baseline and common complete cohort not directly comparable. Source selection and algorithm exploration reuse validation; no external validation. No test evaluation.'}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
if __name__=='__main__': main()
