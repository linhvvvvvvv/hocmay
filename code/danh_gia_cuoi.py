"""Final frozen XGBoost M3 evaluation; calibration on validation, internal test."""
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, log_loss
from xgboost import DMatrix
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
    p.add_argument('--out',default='results/danh_gia_cuoi')
    p.add_argument('--snapshot',default='results/rxnorm_snapshot.csv')
    p.add_argument('--ml-meta',default='results/so_sanh_thuat_toan/metadata.json')
    p.add_argument('--hybrid-meta',default='results/hybrid/metadata.json')
    p.add_argument('--hybrid',default='results/hybrid/hybrid_theo_ho_so.csv')
    p.add_argument('--verification-only',action='store_true',help='Smoke check only, validation, not official')
    a=p.parse_args(); a.evaluate_test=not a.verification_only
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
    df['eligible']=df[G].notna()&df[D].notna()&df.gerabs_status.eq('FULLY_MAPPED_TO_ACB_SCALE')&df.ddi_status.eq('ALL_COMPONENTS_MATCHED_TO_DOWNLOAD')
    if (df.loc[df.eligible,[G,D]]<0).any().any(): raise ValueError('Diem am khong hop le.')
    if a.verification_only: df=df[df.split.ne('test')].copy()
    cohort=[]
    for s,ds in df.groupby('split'):
        for label,sub in [('all',ds),('included',ds[ds.eligible]),('excluded',ds[~ds.eligible])]:
            cohort.append(dict(split=s,group=label,n=len(sub),fall_n=int(sub.fall_reported.sum()),fall_rate=float(sub.fall_reported.mean()) if len(sub) else None))
    tr=df[df.split.eq('train')&df.eligible]; va=df[df.split.eq('validation')&df.eligible]
    te=df[df.split.eq('test')&df.eligible] if a.evaluate_test else va
    for part in [tr,va]+([te] if a.evaluate_test else []):
        if part.fall_reported.nunique()!=2: raise ValueError('Tap du lieu thieu mot lop.')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    assert len(tr)==132833 and len(va)==33102 and int(va.fall_reported.sum())==864, 'Unexpected cohort'
    hm=json.loads(Path(a.hybrid_meta).read_text(encoding='utf-8-sig')); mm=json.loads(Path(a.ml_meta).read_text(encoding='utf-8-sig'))
    frozen='a19f40f2c5b7d14a242fb8dda02fa1795e15a475c38f85b5030d3d6597695597'
    assert snapshot==frozen==sha(a.snapshot)==mm['snapshot_sha256']==hm['snapshot_sha256'], 'Snapshot mismatch'
    hashes={k:sha(getattr(a,k)) for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split','ml_meta','hybrid_meta','hybrid','snapshot']}
    for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split']: assert hashes[k]==mm['input_hashes'][k]==hm['input_hashes'][k], 'Input mismatch: '+k
    assert hashes['ml_meta']==hm['input_hashes']['ml_meta'] and hm['settings']==mm['settings']['XGB'] and hm['ml_variant']=='M3' and hm['ml_algorithm']=='XGB' and not hm['test_evaluated'] and not mm['test_evaluated'], 'Model metadata mismatch'
    versions=dict(sklearn=sklearn.__version__,xgboost=xgboost.__version__,pandas=pd.__version__,numpy=np.__version__)
    assert a.verification_only or versions==hm['versions'], 'Use same library environment as Hybrid'
    print('Frozen snapshot and inputs verified.',flush=True)
    def save(data,name): pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    y=tr.fall_reported.to_numpy(int); vy=va.fall_reported.to_numpy(int); ty=te.fall_reported.to_numpy(int)
    def fit(nums):
        feat=nums+['sex']; pre=ColumnTransformer([('num',SimpleImputer(strategy='median'),nums),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['sex'])]); model=make_pipeline(pre,XGBClassifier(**mm['settings']['XGB'])); model.fit(tr[feat],y,xgbclassifier__sample_weight=compute_sample_weight('balanced',y)); return model,feat
    def scores(model,feat,part):
        X=model.steps[0][1].transform(part[feat]); margin=model.steps[1][1].predict(X,output_margin=True).astype(float); return margin,model.predict_proba(part[feat])[:,1].astype(float)
    def calibrate(m):
        c=LogisticRegression(C=1e6,max_iter=1000); c.fit(m.reshape(-1,1),vy); assert c.coef_[0,0]>0,'Nonpositive calibration slope'; return c
    def cp(c,m): return c.predict_proba(m.reshape(-1,1))[:,1]
    print('Fit M3 and M0 comparator...',flush=True)
    model,feat=fit(['age_years','n_unique_meds',G,D]); vm,vr=scores(model,feat,va)
    ref=pd.read_csv(a.hybrid,dtype={k:'string' for k in KEY}); joined=va[KEY].merge(ref[KEY+['ml_raw_score']],on=KEY,how='left',validate='one_to_one')
    assert joined.ml_raw_score.notna().all() and ref.ml_raw_score.notna().sum()==len(va),'Hybrid ML coverage mismatch'
    error=float(np.max(np.abs(vr-joined.ml_raw_score.to_numpy(float)))); print('Validation score max difference:',error,flush=True); assert a.verification_only or error<1e-6,'Validation predictions differ from Hybrid'
    c=calibrate(vm); vc=cp(c,vm); pr,re,ths=precision_recall_curve(vy,vc); f1=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-15); t=float(ths[np.flatnonzero(f1==f1.max())[-1]])
    m0,f0=fit(['age_years','n_unique_meds']); v0m,v0r=scores(m0,f0,va); c0=calibrate(v0m)
    freeze=dict(snapshot_sha256=frozen,model='XGB M3',settings=mm['settings']['XGB'],threshold=t,threshold_rule='Maximum validation F1; highest threshold on ties; research only',calibration_intercept=float(c.intercept_[0]),calibration_slope=float(c.coef_[0,0]),M0_calibration_intercept=float(c0.intercept_[0]),M0_calibration_slope=float(c0.coef_[0,0]),input_hashes=hashes,versions=versions,verification_only=a.verification_only)
    (out/'frozen_config.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    tm,raw=scores(model,feat,te); cal=cp(c,tm); bm,base=scores(m0,f0,te); basecal=cp(c0,bm); testname='verification_validation' if a.verification_only else 'test'
    rows=[]
    for sp,yy,ps in [('validation',vy,[vr,vc,v0r,cp(c0,v0m)]),(testname,ty,[raw,cal,base,basecal])]:
        for (v,stage),p in zip([('M3','raw'),('M3','calibrated'),('M0','raw'),('M0','calibrated')],ps):
            rows.append(dict(split=sp,model=v,stage=stage,n=len(yy),fall_n=int(yy.sum()),prevalence=float(yy.mean()),roc_auc=roc_auc_score(yy,p),average_precision=average_precision_score(yy,p),brier=brier_score_loss(yy,p),log_loss=log_loss(yy,p,labels=[0,1]),mean_probability=float(p.mean())))
    save(rows,'metrics_final'); print(pd.DataFrame(rows).to_string(index=False),flush=True)
    cls=[]
    for sp,yy,pp in [('validation',vy,vc),(testname,ty,cal)]:
        tn,fp,fn,tp=map(int,confusion_matrix(yy,pp>=t,labels=[0,1]).ravel()); div=lambda a,b:a/b if b else 0.
        cls.append(dict(split=sp,threshold=t,tn=tn,fp=fp,fn=fn,tp=tp,sensitivity=div(tp,tp+fn),specificity=div(tn,tn+fp),precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn)))
    save(cls,'classification_threshold'); print(pd.DataFrame(cls).to_string(index=False),flush=True); save(cohort,'cohort_coverage')
    pred=te[KEY].copy(); pred['fall_reported']=ty; pred['M3_raw']=raw; pred['M3_calibrated']=cal; pred['M0_raw']=base; pred['M0_calibrated']=basecal; pred['M3_predicted']=cal>=t; save(pred,'predictions_test_PRIVATE')
    vp=va[KEY].copy(); vp['ml_calibrated_probability']=vc; hy=ref.merge(vp,on=KEY,how='left',validate='one_to_one'); assert hy.ml_calibrated_probability.notna().equals(hy.ml_raw_score.notna()); save(hy,'hybrid_validation_calibrated_PRIVATE')
    for mode in ['ROC','PR']:
        fig,ax=plt.subplots(figsize=(6.4,4.8))
        for label,p in [('M3 XGBoost',raw),('M0 XGBoost (same cohort)',base)]:
            if mode=='ROC': x,z,_=roc_curve(ty,p); score=roc_auc_score(ty,p)
            else: z,x,_=precision_recall_curve(ty,p); score=average_precision_score(ty,p)
            ax.plot(x,z,label=f'{label}: {score:.4f}')
        if mode=='ROC': ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else: ax.axhline(ty.mean(),linestyle='--',color='gray',label=f'Prevalence: {ty.mean():.4f}'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(mode+' - '+testname); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/(mode.lower()+'_test.png'),dpi=180); plt.close(fig)
    bins=[]; fig,ax=plt.subplots(figsize=(6.4,4.8)); ax.plot([0,1],[0,1],'--',color='gray',label='Ideal')
    for label,p in [('raw',raw),('calibrated',cal)]:
        b=pd.DataFrame([dict(score=label,bin=i,n=len(idx),mean_probability=float(p[idx].mean()),observed_fraction=float(ty[idx].mean())) for i,idx in enumerate(np.array_split(np.argsort(p,kind='stable'),10),1)]); bins.append(b); ax.plot(b.mean_probability,b.observed_fraction,'o-',label=label)
    ax.set(xlabel='Mean predicted probability',ylabel='Observed FALL fraction',title='Calibration - '+testname,xlim=(0,1),ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(out/'calibration_test.png',dpi=180); plt.close(fig); save(pd.concat(bins),'calibration_bins_test')
    fig,ax=plt.subplots(figsize=(6.4,4.8)); b=bins[1]; lim=max(b.mean_probability.max(),b.observed_fraction.max())*1.15; ax.plot([0,lim],[0,lim],'--',color='gray'); ax.plot(b.mean_probability,b.observed_fraction,'o-'); ax.set(xlim=(0,lim),ylim=(0,lim),xlabel='Mean calibrated probability',ylabel='Observed FALL fraction',title='Calibration after sigmoid (zoom)'); fig.tight_layout(); fig.savefig(out/'calibration_test_zoom.png',dpi=180); plt.close(fig)
    print('Bootstrap confidence intervals...',flush=True)
    def bootmetrics(yy,r,c,b,bc):
        au=roc_auc_score(yy,r); ap=average_precision_score(yy,r); a0=roc_auc_score(yy,b); p0=average_precision_score(yy,b); br=brier_score_loss(yy,c); b0=brier_score_loss(yy,bc)
        return [au,ap,brier_score_loss(yy,r),br,a0,p0,b0,au-a0,ap-p0,br-b0]
    rng=np.random.default_rng(42); draws=[]; nboot=20 if a.verification_only else 1000
    for i in range(nboot):
        idx=rng.integers(0,len(ty),len(ty)); yy=ty[idx]
        if np.unique(yy).size==2: draws.append(bootmetrics(yy,raw[idx],cal[idx],base[idx],basecal[idx]))
        if (i+1)%200==0: print(f'Bootstrap {i+1}/{nboot}',flush=True)
    assert len(draws)>=.95*nboot; ar=np.asarray(draws); ci=pd.DataFrame(dict(metric=['M3_AUC','M3_AP','M3_Brier_raw','M3_Brier_calibrated','M0_AUC','M0_AP','M0_Brier_calibrated','delta_AUC_M3_minus_M0','delta_AP_M3_minus_M0','delta_Brier_cal_M3_minus_M0'],estimate=bootmetrics(ty,raw,cal,base,basecal),ci_low=np.quantile(ar,.025,axis=0),ci_high=np.quantile(ar,.975,axis=0),n_bootstrap=len(ar))); save(ci,'bootstrap_ci95'); print(ci.to_string(index=False),flush=True)
    print('Exact TreeSHAP...',flush=True)
    X=model.steps[0][1].transform(te[feat]); booster=model.steps[1][1].get_booster(); mat=DMatrix(X); sh=booster.predict(mat,pred_contribs=True,approx_contribs=False); margin=booster.predict(mat,output_margin=True); add_error=float(np.max(np.abs(sh.sum(axis=1)-margin))); assert add_error<1e-4,'SHAP additivity failed'
    names=['Age','Medication count','GerABS','DDI count','Sex']; vals=np.column_stack([sh[:,:4],sh[:,4:-1].sum(axis=1)]); imp=pd.DataFrame({'feature':names,'mean_abs_shap_log_odds':np.abs(vals).mean(axis=0)}).sort_values('mean_abs_shap_log_odds',ascending=False); save(imp,'shap_global')
    fig,ax=plt.subplots(figsize=(6.6,4)); ax.barh(imp.feature[::-1],imp.mean_abs_shap_log_odds[::-1]); ax.set(xlabel='Mean absolute SHAP (raw log-odds)',title='TreeSHAP - '+testname); fig.tight_layout(); fig.savefig(out/'shap_global.png',dpi=180); plt.close(fig)
    pp=cal>=t; groups={'TP':(ty==1)&pp,'FP':(ty==0)&pp,'FN':(ty==1)&~pp,'TN':(ty==0)&~pp}; examples=[]; rng=np.random.default_rng(42)
    for kind,mask in groups.items():
        pool=np.flatnonzero(mask); count=min(len(pool),3 if kind=='TP' else 2)
        for j,k in enumerate(rng.choice(pool,size=count,replace=False),1):
            label=f'{kind}_{j}'; row=dict(example=label,y_true=int(ty[k]),predicted=int(pp[k]),raw_score=float(raw[k]),calibrated_probability=float(cal[k]),base_log_odds=float(sh[k,-1]),raw_log_odds=float(margin[k])); row.update({f'value_{n}':te.iloc[k][f] for n,f in zip(names,['age_years','n_unique_meds',G,D,'sex'])}); row.update({f'SHAP_{n}':float(v) for n,v in zip(names,vals[k])}); examples.append(row)
            fig,ax=plt.subplots(figsize=(6.8,4)); v=vals[k]; ix=np.argsort(np.abs(v)); ax.barh(np.array(names)[ix],v[ix],color=['#b54747' if x>0 else '#3979a8' for x in v[ix]]); ax.axvline(0,color='gray'); ax.set(xlabel='SHAP contribution to raw log-odds',title=f'{label}: observed={ty[k]}, calibrated p={cal[k]:.4f}'); fig.tight_layout(); fig.savefig(out/('shap_'+label+'.png'),dpi=180); plt.close(fig)
    save(examples,'shap_local_examples')
    meta=dict(**freeze,test_evaluated=not a.verification_only,calibrated=True,validation_score_max_difference=error,shap_additivity_max_error=add_error,shap_scale='Raw weighted XGB log-odds, summed sex one-hot contributions; no causal interpretation',bootstrap=f'{nboot} paired case-level percentile resamples, seed 42, conditional on fitted model and cohort',limitations='Internal test previously inspected for baseline; no external validation. Complete-case selection bias. FALL reporting among eligible FAERS reports, not future risk. Threshold exploratory, not clinical. Rule-based evaluation remains validation only.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8'); print('DONE:',out,flush=True)
if __name__=='__main__': main()
