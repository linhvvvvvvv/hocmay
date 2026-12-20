"""N12 Hybrid validation demo: XGBoost M3 + independent Rule-based v2.1.
Run from official project root. No test evaluation; raw scores are uncalibrated.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from xgboost import XGBClassifier

KEY=['primaryid','caseid']; G='gerabs_2018_total'; D='ddi_documented_pair_count_full_mapping'
RAW=KEY+['caseversion','fall_reported','age_years','sex','n_unique_meds']
RULES=['R01','R02','R03','R04','R05','R06']
FLAGS=RULES+['hard_stop','incomplete']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def readjson(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def require(cond,msg):
    if not cond: raise ValueError(msg)

def display_state(rule_state, score):
    # Score has NO power to alter rule state. No combined probability.
    return rule_state, 'ML_UNAVAILABLE' if pd.isna(score) else 'ML_RAW_SCORE_AVAILABLE'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in {'gerabs':'results/gerabs/05_ML_GHEP_GerABS_2018.csv','ddi':'results/ddi/05_ML_GHEP_DDI.csv','gerabs-meta':'results/gerabs/07_THONG_KE.json','ddi-meta':'results/ddi/07_THONG_KE.json','split':'results/hieu_chuan_baseline/split_manifest.csv','rules':'results/rule_based/rule_based_theo_ho_so.csv','rule-meta':'results/rule_based/metadata.json','ml-meta':'results/so_sanh_thuat_toan/metadata.json','out':'results/hybrid'}.items(): p.add_argument('--'+name,default=default)
    a=p.parse_args(); gm=readjson(a.gerabs_meta); dm=readjson(a.ddi_meta); rm=readjson(a.rule_meta); mm=readjson(a.ml_meta)
    snapshot=gm.get('rxnorm_snapshot_sha256')
    require(bool(snapshot) and snapshot==dm.get('rxnorm_snapshot_sha256')==rm.get('snapshot_sha256')==mm.get('snapshot_sha256'),'Snapshot mismatch: rerun drug features, model comparison and rules on same snapshot.')
    require('DDInter' in dm.get('source',''),'Use DDInter, not DrugBank.')
    require(rm.get('rule_version')=='2.1-atc-N02BF-QC' and rm.get('ml_trained') is False and rm.get('test_evaluated') is False,'Expected independent Rule-based v2.1 validation output.')
    require(mm.get('test_evaluated') is False,'Expected validation-only comparison metadata.')
    hashes={k:sha(getattr(a,k)) for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split','rules','rule_meta','ml_meta']}
    for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split']:
        require(mm.get('input_hashes',{}).get(k)==hashes[k],f'Model comparison input changed: {k}. Rerun comparison.')
    for k in ['ddi','ddi_meta','split']:
        require(rm.get('input_hashes',{}).get(k)==hashes[k],f'Rule input changed: {k}. Rerun rules.')
    dtype={k:'string' for k in KEY+['sex']}
    g=pd.read_csv(a.gerabs,usecols=RAW+[G,'gerabs_status'],dtype=dtype)
    d=pd.read_csv(a.ddi,usecols=RAW+[D,'ddi_status','ddi_major_count'],dtype=dtype)
    for f in [g,d]: require(not f[KEY].isna().any().any() and not f.duplicated(KEY).any(),'Missing or duplicate report IDs.')
    df=g.merge(d,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_ddi'))
    require(df['_merge'].eq('both').all(),'GerABS and DDI report IDs differ.')
    for c in RAW[2:]:
        x,y=df[c],df[c+'_ddi']; require(((x.eq(y)).fillna(False)|(x.isna()&y.isna())).all(),'Base fields differ: '+c)
    df=df[RAW+[G,D,'gerabs_status','ddi_status','ddi_major_count']].copy()
    for c in ['age_years','n_unique_meds','fall_reported','caseversion',G,D]: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df[df.fall_reported.isin([0,1])&df.caseid.notna()].sort_values(['caseid','caseversion'],na_position='first').drop_duplicates('caseid',keep='last')
    df=df[df.age_years.isna()|df.age_years.between(65,115)].copy()
    df['sex']=df.sex.fillna('UNKNOWN').str.upper().str.strip().where(lambda x:x.isin(['F','M']),'UNKNOWN')
    s=pd.read_csv(a.split,dtype={'caseid':'string'})
    require(not s.caseid.duplicated().any() and s.split.isin(['train','validation','test']).all(),'Invalid split manifest.')
    df=df.merge(s,on='caseid',how='outer',indicator=True,validate='one_to_one')
    require(df['_merge'].eq('both').all(),'Split mismatch.')
    df=df[df.split.isin(['train','validation'])].copy()
    df['ml_available']=df[G].notna()&df[D].notna()&df.gerabs_status.eq('FULLY_MAPPED_TO_ACB_SCALE')&df.ddi_status.eq('ALL_COMPONENTS_MATCHED_TO_DOWNLOAD')
    require(not (df.loc[df.ml_available,[G,D]]<0).any().any(),'Negative drug feature.')
    tr=df[df.split.eq('train')&df.ml_available]; va=df[df.split.eq('validation')].copy(); eligible=va.ml_available
    require(tr.fall_reported.nunique()==2 and va.loc[eligible,'fall_reported'].nunique()==2,'Missing outcome class.')
    r=pd.read_csv(a.rules,dtype={k:'string' for k in KEY})
    require(not r[KEY].isna().any().any() and not r.duplicated(KEY).any(),'Rule IDs missing or duplicate.')
    for c in FLAGS:
        require(r[c].notna().all() and r[c].isin([True,False]).all(),f'Invalid boolean: {c}')
    expected_hard=r[['R01','R02','R03']].any(axis=1)
    expected_state=np.select([expected_hard,r.R04,r.R05,r.R06],['HARD_STOP_REVIEW','PRIORITY_REVIEW','MAJOR_REVIEW','INCOMPLETE_REVIEW'],default='NO_TARGET_RULE_DETECTED')
    require((r.hard_stop==expected_hard).all() and (r.rule_state==expected_state).all() and (r.incomplete==r.R06).all(),'Rule output inconsistent.')
    require(len(r)==rm['n_validation'] and int(r.hard_stop.sum())==rm['n_hard_stop'],'Rule metadata counts mismatch.')
    # Fit ONLY M3 with the original configuration and complete cohort.
    nums=['age_years','n_unique_meds',G,D]; feat=nums+['sex']
    settings=mm['settings']['XGB']; pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['sex'])])
    model=make_pipeline(pre,XGBClassifier(**settings))
    y=tr.fall_reported.astype(int); model.fit(tr[feat],y,xgbclassifier__sample_weight=compute_sample_weight('balanced',y))
    va['ml_raw_score']=np.nan; va.loc[eligible,'ml_raw_score']=model.predict_proba(va.loc[eligible,feat])[:,1]
    vy=va.loc[eligible,'fall_reported'].astype(int); score=va.loc[eligible,'ml_raw_score']
    ml_metrics=dict(n_train=len(tr),n_validation_scored=len(vy),fall_validation_scored=int(vy.sum()),roc_auc=roc_auc_score(vy,score),average_precision=average_precision_score(vy,score),brier_raw=brier_score_loss(vy,score),mean_raw_score=float(score.mean()))
    h=va[KEY+['ml_available','ml_raw_score','gerabs_status','ddi_status','ddi_major_count']].merge(r,on=KEY,how='outer',validate='one_to_one',indicator=True)
    require(h['_merge'].eq('both').all(),'Rule and validation report IDs differ. Rerun rules.')
    require((h.R05==h.ddi_major_count.gt(0)).all(),'Major rule and DDInter counts differ.')
    require((h.ml_available==h.ml_raw_score.notna()).all(),'ML availability inconsistent.')
    pairs=[display_state(s,v) for s,v in zip(h.rule_state,h.ml_raw_score)]
    h['hybrid_alert']=[x[0] for x in pairs]; h['ml_status']=[x[1] for x in pairs]; h=h.drop(columns='_merge')
    require((h.hybrid_alert==h.rule_state).all(),'Hybrid must preserve rule state.')
    tests=[]
    for state in ['HARD_STOP_REVIEW','PRIORITY_REVIEW','MAJOR_REVIEW','INCOMPLETE_REVIEW','NO_TARGET_RULE_DETECTED']:
        for v in [0.01,0.99,np.nan]:
            actual,ml=display_state(state,v); tests.append(dict(input_rule=state,input_ml_score=v,output_rule=actual,ml_status=ml,passed=actual==state and ml==('ML_UNAVAILABLE' if pd.isna(v) else 'ML_RAW_SCORE_AVAILABLE')))
    tests=pd.DataFrame(tests); require(tests.passed.all(),'Integration tests failed.')
    n=len(h); hard=h.hard_stop; avail=h.ml_available
    stats=[('validation_total',n),('ml_available',int(avail.sum())),('ml_unavailable',int((~avail).sum())),('hard_stop_total',int(hard.sum())),('hard_stop_ml_available',int((hard&avail).sum())),('hard_stop_ml_unavailable',int((hard&~avail).sum())),('hard_stop_preserved',int((hard&h.hybrid_alert.eq('HARD_STOP_REVIEW')).sum()))]
    stats=pd.DataFrame(stats,columns=['metric','n_reports']); stats['percent_of_validation']=100*stats.n_reports/n
    cross=pd.crosstab(h.hybrid_alert,h.ml_status).reset_index()
    # Select representative examples by state and score availability, omit IDs.
    examples=h.sort_values(KEY).drop_duplicates(['hybrid_alert','ml_status']).drop(columns=KEY)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('hybrid_theo_ho_so',h),('thong_ke_hybrid',stats),('canh_bao_theo_kha_nang_ml',cross),('vi_du_hybrid',examples),('kiem_thu_tich_hop',tests),('ml_validation_metrics',pd.DataFrame([ml_metrics]))]: frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    meta=dict(snapshot_sha256=snapshot,input_hashes=hashes,rule_version=rm['rule_version'],ml_algorithm='XGB',ml_variant='M3',settings=settings,ml_metrics=ml_metrics,versions=dict(sklearn=sklearn.__version__,xgboost=xgboost.__version__,pandas=pd.__version__,numpy=np.__version__),comparison_versions=mm.get('versions'),test_evaluated=False,calibrated=False,rule_state_preserved=True,limitations='Validation prototype; raw weighted-model score, not a calibrated probability or future fall risk. ML unavailable outside complete cohort; rules run on all validation reports. No confirmed concomitant drug use; no clinical validation. No rule detected is not evidence of safety. Synthetic integration checks are not clinical accuracy.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(stats.to_string(index=False)); print(cross.to_string(index=False)); print(ml_metrics); print(f'Integration checks: {tests.passed.sum()}/{len(tests)} passed')
if __name__=='__main__': main()
