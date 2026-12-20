"""N12 - independent medication screening; run from official project root.
Research prototype, not a clinical decision tool. No ML, no test evaluation.
"""
import argparse, hashlib, json, time, re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
from urllib.request import urlopen, Request
from urllib.parse import urlencode
import pandas as pd

BEERS='https://doi.org/10.1111/jgs.18372'
RXCLASS='https://lhncbc.nlm.nih.gov/RxNav/APIs/api-RxClass.getClassMembers.html'
ATC='https://atcddd.fhi.no/atc_ddd_index/'
# ATC ingredient-level proxies: conservative, not exact clinical equivalence.
# WHO ATC N02BF: https://atcddd.fhi.no/atc_ddd_index/?code=N02BF
# Gabapentinoids belong to the Beers Table 5 CNS criterion, even when ATC places them outside N03A.
CLASSES={'N03A':'antiepileptic','N02BF':'gabapentinoid','N05A':'antipsychotic','N05BA':'benzodiazepine',
         'N05CD':'benzodiazepine','N03AE':'benzodiazepine','N05CF':'z_drug',
         'N02A':'opioid','N07BC':'opioid','N06AA':'tca','N06AB':'ssri',
         'N06AX':'snri','M03B':'muscle_relaxant'}
SNRI={'VENLAFAXINE','DESVENLAFAXINE','DULOXETINE','MILNACIPRAN','LEVOMILNACIPRAN'}
TCA=set('AMITRIPTYLINE AMOXAPINE CLOMIPRAMINE DESIPRAMINE DOXEPIN IMIPRAMINE NORTRIPTYLINE PROTRIPTYLINE TRIMIPRAMINE DOSULEPIN LOFEPRAMINE OPIPRAMOL'.split())
Z={'ESZOPICLONE','ZALEPLON','ZOLPIDEM'}
GABA={'GABAPENTIN','PREGABALIN'}
# Beers Table 7 ingredient subset. Doxepin >6 mg/day requires dose verification.
# Clidinium-chlordiazepoxide is a listed combination: use clidinium as proxy.
AC=set('AMITRIPTYLINE AMOXAPINE CLOMIPRAMINE DESIPRAMINE IMIPRAMINE NORTRIPTYLINE PAROXETINE PROCHLORPERAZINE PROMETHAZINE BROMPHENIRAMINE CHLORPHENIRAMINE CYPROHEPTADINE DIMENHYDRINATE DIPHENHYDRAMINE DOXYLAMINE HYDROXYZINE MECLIZINE TRIPROLIDINE DARIFENACIN FESOTERODINE FLAVOXATE OXYBUTYNIN SOLIFENACIN TOLTERODINE TROSPIUM BENZTROPINE TRIHEXYPHENIDYL CHLORPROMAZINE CLOZAPINE OLANZAPINE PERPHENAZINE ATROPINE CLIDINIUM DICYCLOMINE HOMATROPINE HYOSCYAMINE SCOPOLAMINE CYCLOBENZAPRINE ORPHENADRINE'.split())
AC_CONDITIONAL={'DOXEPIN'}
ACCEPT={'RXNORM_MAPPED','MANUALLY_VERIFIED'}
KEY=['primaryid','caseid']; RULES=['R01','R02','R03','R04','R05','R06']

def clean(s): return re.sub(r'\s+',' ',str(s or '').strip()).upper()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def fetch_classes(cache):
    cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(set); evidence=[]
    for code,group in CLASSES.items():
        file=cache/(code+'.json')
        if not file.exists():
            url='https://rxnav.nlm.nih.gov/REST/rxclass/classMembers.json?'+urlencode({'classId':code,'relaSource':'ATC','trans':'0','ttys':'IN'})
            error=None
            for attempt in range(3):
                try:
                    with urlopen(Request(url,headers={'User-Agent':'N12-academic-research/1.0'}),timeout=40) as r: payload=json.load(r)
                    if not payload.get('drugMemberGroup',{}).get('drugMember'): raise ValueError('Empty RxClass response')
                    file.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8'); error=None; break
                except Exception as e: error=e; time.sleep(1+attempt)
            if error: raise RuntimeError(f'RxClass {code} failed: {error}. Rerun; cache retained.')
            time.sleep(.3)
        members=json.loads(file.read_text(encoding='utf-8'))['drugMemberGroup']['drugMember']
        if not members: raise ValueError(f'Empty class {code}')
        n=0
        for member in members:
            mc=member['minConcept']; name=clean(mc['name']); attrs=member.get('nodeAttr',[])
            codes=[x.get('attrValue','') for x in attrs if x.get('attrName')=='SourceId']
            if mc.get('tty')!='IN' or not name: continue
            if code=='N05A' and (name=='LITHIUM' or (codes and all(c.startswith('N05AN') for c in codes))): continue
            if code=='N07BC' and name not in {'METHADONE','BUPRENORPHINE'}: continue
            if code=='N06AA' and name not in TCA: continue
            if code=='N06AX' and name not in SNRI: continue
            if code=='N05CF' and name not in Z: continue
            groups[name].add(group); evidence.append({'ingredient':name,'group':group,'rxclass_query':code,'source_atc_ids':'|'.join(codes),'rxcui':mc['rxcui'],'source':RXCLASS}); n+=1
        print(f'RxClass {code}: {n} retained rows',flush=True)
        if n==0: raise ValueError(f'No retained members for {code}; inspect source before proceeding')
    # Anchors prevent silently using an empty/wrong class response.
    anchors={'GABAPENTIN':'gabapentinoid','PREGABALIN':'gabapentinoid','SERTRALINE':'ssri','DIAZEPAM':'benzodiazepine','MORPHINE':'opioid','QUETIAPINE':'antipsychotic','AMITRIPTYLINE':'tca','DULOXETINE':'snri','ZOLPIDEM':'z_drug','CYCLOBENZAPRINE':'muscle_relaxant'}
    failed=[]
    for name, expected in anchors.items():
        actual=groups.get(name,set())
        ok=expected in actual
        print(f'Anchor QC {name}: expected={expected}, found={sorted(actual)} -> {"PASS" if ok else "FAIL"}',flush=True)
        if not ok: failed.append(f'{name}: expected {expected}, got {sorted(actual)}')
    if failed:
        raise ValueError('RxClass anchor QC failed: ' + '; '.join(failed) + f'. Cache: {cache.resolve()}')
    for name in sorted(AC): evidence.append({'ingredient':name,'group':'beers_table7_strong_ac','source':BEERS,'rxclass_query':'','source_atc_ids':'','rxcui':''})
    return groups,pd.DataFrame(evidence).drop_duplicates()

def evaluate(names, groups, major=False, incomplete=False):
    names=set(names); cns={n for n in names if groups.get(n)}
    antichol=names&AC
    opioid={n for n in names if 'opioid' in groups.get(n,set())}
    benzo={n for n in names if 'benzodiazepine' in groups.get(n,set())}
    gaba=names&GABA
    flags={'R01':len(cns)>=3,'R02':len(antichol)>=2,'R03':bool(opioid and benzo),'R04':bool(opioid and gaba),'R05':bool(major),'R06':bool(incomplete or names&AC_CONDITIONAL)}
    hard=any(flags[r] for r in ['R01','R02','R03'])
    state='HARD_STOP_REVIEW' if hard else 'PRIORITY_REVIEW' if flags['R04'] else 'MAJOR_REVIEW' if flags['R05'] else 'INCOMPLETE_REVIEW' if flags['R06'] else 'NO_TARGET_RULE_DETECTED'
    return dict(**flags,hard_stop=hard,rule_state=state,incomplete=flags['R06'],n_cns=len(cns),n_ac=len(antichol),evidence_cns='|'.join(sorted(cns)),evidence_ac='|'.join(sorted(antichol)),evidence_opioid='|'.join(sorted(opioid)),evidence_benzo='|'.join(sorted(benzo)),evidence_gaba='|'.join(sorted(gaba)),dose_review='|'.join(sorted(names&AC_CONDITIONAL)))

def selftest():
    g={'GABAPENTIN':{'gabapentinoid'},'SERTRALINE':{'ssri'},'DIAZEPAM':{'benzodiazepine'},'MORPHINE':{'opioid'},'AMITRIPTYLINE':{'tca'},'PREGABALIN':{'gabapentinoid'}}
    cases=[('three_cns',['GABAPENTIN','SERTRALINE','DIAZEPAM'],False,False,{'R01'}),('two_cns',['SERTRALINE','DIAZEPAM'],False,False,set()),('two_ac',['AMITRIPTYLINE','OXYBUTYNIN'],False,False,{'R02'}),('opioid_benzo',['MORPHINE','DIAZEPAM'],False,False,{'R03'}),('opioid_gaba',['MORPHINE','PREGABALIN'],False,False,{'R04'}),('major',['METFORMIN'],True,False,{'R05'}),('unknown',[],False,True,{'R06'}),('duplicate',['DIAZEPAM']*3,False,False,set()),('hard_incomplete',['MORPHINE','DIAZEPAM'],True,True,{'R03','R05','R06'}),('dose_unknown',['DOXEPIN','OXYBUTYNIN'],False,False,{'R06'}),('gabapentinoid_cns',['PREGABALIN','SERTRALINE','DIAZEPAM'],False,False,{'R01'}),('multiple',['MORPHINE','DIAZEPAM','PREGABALIN'],False,False,{'R01','R03','R04'}),('no_match',['METFORMIN'],False,False,set())]
    rows=[]
    for name,drugs,m,i,expected in cases:
        r=evaluate(drugs,g,m,i); actual={k for k in RULES if r[k]}
        expected_hard=bool(expected&{'R01','R02','R03'})
        rows.append(dict(test=name,expected='|'.join(sorted(expected)),actual='|'.join(sorted(actual)),state=r['rule_state'],passed=actual==expected and r['hard_stop']==expected_hard))
    assert all(r['passed'] for r in rows)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--medications',default=str(Path.home()/'Downloads'/'FAERS_2025_65plus_medications.csv'))
    p.add_argument('--rxnorm',default='results/rxnorm_snapshot.csv')
    p.add_argument('--ddi',default='results/ddi/05_ML_GHEP_DDI.csv')
    p.add_argument('--ddi-meta',default='results/ddi/07_THONG_KE.json')
    p.add_argument('--split',default='results/hieu_chuan_baseline/split_manifest.csv')
    p.add_argument('--class-cache',default='data_docs/rxclass_atc_rule_based')
    p.add_argument('--out',default='results/rule_based'); p.add_argument('--self-test',action='store_true')
    a=p.parse_args(); tests=selftest(); print(tests.to_string(index=False)); print(f'{len(tests)}/{len(tests)} passed')
    if a.self_test: return
    for k in ['medications','rxnorm','ddi','ddi_meta','split']:
        if not Path(getattr(a,k)).is_file(): raise FileNotFoundError(f'{k}: {getattr(a,k)}')
    meta=json.loads(Path(a.ddi_meta).read_text(encoding='utf-8-sig'))
    if 'DDInter' not in meta.get('source','') or sha(a.rxnorm)!=meta.get('rxnorm_snapshot_sha256'): raise ValueError('RxNorm snapshot differs from DDI; use same snapshot or rerun DDI first.')
    groups,ref=fetch_classes(a.class_cache)
    cache=pd.read_csv(a.rxnorm,dtype=str,keep_default_na=False)
    cache['raw']=cache.ingredient_provisional.map(clean)
    if cache.raw.duplicated().any(): raise ValueError('Duplicate raw names in RxNorm snapshot')
    mapping={r.raw:clean(r.ingredient_verified) for r in cache.itertuples() if r.mapping_status in ACCEPT and clean(r.ingredient_verified) and '|' not in r.ingredient_verified}
    cols=KEY+['caseversion','age_years','fall_reported','ddi_major_count','ddi_status','ddi_rxnorm_unresolved' ]
    cols[-1]='ddi_n_rxnorm_unresolved'
    df=pd.read_csv(a.ddi,usecols=cols,dtype={k:str for k in KEY}); df=df[df.fall_reported.isin([0,1])].sort_values(['caseid','caseversion'],na_position='first').drop_duplicates('caseid',keep='last'); df=df[df.age_years.isna()|df.age_years.between(65,115)]
    s=pd.read_csv(a.split,dtype=str)
    if s.caseid.duplicated().any() or set(df.caseid)!=set(s.caseid): raise ValueError('Split mismatch')
    v=df.merge(s,on='caseid',validate='one_to_one').query("split=='validation'").copy(); keys=set(zip(v.primaryid,v.caseid))
    names=defaultdict(set); unknown=set(); seen=set()
    for chunk in pd.read_csv(a.medications,usecols=KEY+['prod_ai_reported','drugname_reported'],dtype=str,keep_default_na=False,chunksize=100000):
        for pid,cid,prod,drug in chunk[KEY+['prod_ai_reported','drugname_reported']].itertuples(index=False,name=None):
            key=(pid,cid)
            if key not in keys: continue
            seen.add(key); raw=clean(prod); parts={clean(x) for x in raw.split('\\') if clean(x)} if raw else {clean(drug)}
            for part in parts or {''}:
                n=mapping.get(part)
                if n: names[key].add(n)
                else: unknown.add(key)
    if seen!=keys: raise ValueError(f'{len(keys-seen)} validation reports missing medications; verify original file.')
    rows=[]
    for r in v.itertuples():
        key=(r.primaryid,r.caseid)
        # Incompleteness of DDI coverage is distinct from unknown ingredients.
        incomplete=key in unknown or r.ddi_n_rxnorm_unresolved>0 or r.ddi_status!='ALL_COMPONENTS_MATCHED_TO_DOWNLOAD' or pd.isna(r.age_years)
        rr=evaluate(names[key],groups,r.ddi_major_count>0,incomplete)
        rows.append(dict(primaryid=key[0],caseid=key[1],**rr,rxnorm_incomplete=key in unknown,ddi_incomplete=r.ddi_status!='ALL_COMPONENTS_MATCHED_TO_DOWNLOAD',age_unknown=pd.isna(r.age_years)))
    result=pd.DataFrame(rows); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    summary=pd.DataFrame([{'rule':r,'n_reports':int(result[r].sum()),'percent':100*result[r].mean()} for r in RULES]); states=result.rule_state.value_counts().rename_axis('state').reset_index(name='n_reports'); states['percent']=100*states.n_reports/len(result)
    examples=result.drop_duplicates('rule_state').drop(columns=KEY)
    for name,data in [('danh_muc_nhom_thuoc',ref),('kiem_thu_luat',tests),('thong_ke_tung_luat',summary),('thong_ke_canh_bao',states),('rule_based_theo_ho_so',result),('vi_du_rule_based',examples)]: data.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    info=dict(rule_version='2.1-atc-N02BF-QC',snapshot_sha256=sha(a.rxnorm),input_hashes={k:sha(getattr(a,k)) for k in ['medications','rxnorm','ddi','ddi_meta','split']},rxclass_cache_hashes={p.name:sha(p) for p in sorted(Path(a.class_cache).glob('*.json'))},sources=[BEERS,RXCLASS,ATC],n_validation=len(result),n_hard_stop=int(result.hard_stop.sum()),test_evaluated=False,ml_trained=False,run_utc=datetime.now(timezone.utc).isoformat(),limitations='Ingredient-level ATC proxies and Beers Table 7 subset, not exact or exhaustive clinical classification. No confirmed dose, route, indication or concurrent use. Doxepin excluded from R02 counts without dose; R04 exceptions not inferable. Hard-stop is mandatory research review, not a stop-medication order. No detected rule does not establish safety. R01-R04 independent of DDInter pairs; R05 uses documented Major only. R06 flags incomplete information including DDI coverage. Synthetic tests validate logic only.')
    (out/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8'); print(summary.to_string(index=False)); print(states.to_string(index=False))
if __name__=='__main__': main()
