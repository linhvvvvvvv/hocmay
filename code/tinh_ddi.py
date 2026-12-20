#!/usr/bin/env python3
"""N12 - count documented potential DDI pairs in the downloaded DDInter files.
Run from project root. Uses current project's RxNorm snapshot; no label used.
Exact ingredient-name matches only. Missing pairs are not proven safe.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, groupby
from pathlib import Path

# Reuse exactly the same CSV validation and snapshot logic as current ACB code.
from tinh_acb import clean, checked_reader, snapshot_cache, write_csv, ACCEPT

CODES = 'AB DHLPRV'.replace(' ', '')
LEVELS = {'MAJOR', 'MODERATE', 'MINOR', 'UNKNOWN'}
RANK = {'UNKNOWN': 0, 'MINOR': 1, 'MODERATE': 2, 'MAJOR': 3}
FEATURES = ['ddi_n_candidate_components', 'ddi_n_rxnorm_unresolved',
            'ddi_n_verified_not_in_ddinter', 'ddi_n_ddinter_ingredients',
            'ddi_ddinter_ingredient_coverage', 'ddi_n_pairs_among_matched',
            'ddi_n_pairs_not_listed_among_matched', 'ddi_documented_pair_count',
            'ddi_documented_pair_count_full_mapping', 'ddi_major_count',
            'ddi_moderate_count', 'ddi_minor_count', 'ddi_unknown_count', 'ddi_status']


def load_ddinter(folder):
    files, names, levels, stats = {}, defaultdict(set), defaultdict(set), Counter()
    for code in CODES:
        path = folder / f'ddinter_downloads_code_{code}.csv'
        if not path.is_file():
            raise ValueError(f'Thieu file DDInter: {path}')
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        n = 0
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in checked_reader(f, ['DDInterID_A','Drug_A','DDInterID_B','Drug_B','Level']):
                n += 1
                a,b = clean(row['DDInterID_A']),clean(row['DDInterID_B'])
                na,nb = clean(row['Drug_A']),clean(row['Drug_B'])
                level = clean(row['Level']) or 'UNKNOWN'
                if not all([a,b,na,nb]) or level not in LEVELS:
                    raise ValueError(f'Dong DDInter khong hop le: {path.name}: {row}')
                names[na].add(a); names[nb].add(b)
                if a == b:
                    stats['self_pair_rows_excluded'] += 1
                    continue
                levels[tuple(sorted((a,b)))].add(level)
        if not n:
            raise ValueError(f'File DDInter rong: {path}')
        stats['source_rows'] += n
    # Deduplicate repeated and reversed records. A severity conflict is logged;
    # use highest documented known level, not a new clinical assessment.
    pairs = {k:max(v,key=RANK.get) for k,v in levels.items()}
    conflicts = {k:v for k,v in levels.items() if len(v)>1}
    stats.update(unique_pairs=len(pairs), unique_names=len(names),
                 unique_ids=len(set().union(*names.values())),
                 ambiguous_names=sum(len(v)>1 for v in names.values()),
                 pairs_with_conflicting_levels=len(conflicts))
    return names,pairs,conflicts,files,dict(stats)


def classify(path,cache,names):
    result={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in checked_reader(f,['ingredient_provisional']):
            raw=clean(row['ingredient_provisional'])
            if not raw: continue
            hit=cache.get(raw,{})
            status=clean(hit.get('mapping_status')) or 'NOT_QUERIED'
            ing=clean(hit.get('ingredient_verified'))
            ids=names.get(ing,set())
            ddi_id=''
            if status not in ACCEPT or not ing or '|' in ing:
                state='PENDING_RXNORM_QC'
            elif len(ids)==1:
                state='DDINTER_MATCHED'; ddi_id=next(iter(ids))
            elif len(ids)>1:
                state='DDINTER_AMBIGUOUS_NAME'
            else:
                state='NOT_LISTED_IN_DDINTER_DOWNLOAD'
            result[raw]=dict(ingredient_provisional=raw,ingredient_verified=ing,
                mapping_status=status,ddinter_id=ddi_id,ddi_lookup_status=state,
                so_luot_xuat_hien=row.get('so_luot_xuat_hien',''))
    if not result: raise ValueError('Danh muc thuoc rong.')
    return result


def aggregate(db,med,catalog):
    db.execute('CREATE TABLE ing(pid TEXT,cid TEXT,ikey TEXT,state TEXT,PRIMARY KEY(pid,cid,ikey)) WITHOUT ROWID')
    batch=[]; stats=Counter(source_drug_rows=0,medication_rows_missing_id=0,components_missing_name=0,components_not_in_catalog=0)
    with med.open(encoding='utf-8-sig',newline='') as f:
        for row in checked_reader(f,['primaryid','caseid','prod_ai_reported','drugname_reported']):
            stats['source_drug_rows']+=1
            pid,cid=row['primaryid'].strip(),row['caseid'].strip()
            if not pid or not cid:
                stats['medication_rows_missing_id']+=1; continue
            raw=clean(row['prod_ai_reported'])
            parts={clean(x) for x in raw.split('\\') if clean(x)} if raw else {clean(row['drugname_reported'])}
            for name in parts or {''}:
                hit=catalog.get(name)
                if not name: stats['components_missing_name']+=1
                elif hit is None: stats['components_not_in_catalog']+=1
                state=hit['ddi_lookup_status'] if hit else 'PENDING_RXNORM_QC'
                if state=='DDINTER_MATCHED': key='ID:'+hit['ddinter_id']
                elif state!='PENDING_RXNORM_QC': key='IN:'+hit['ingredient_verified']
                else: key='RAW:'+(name or '<MISSING_NAME>')
                batch.append((pid,cid,key,state))
            if len(batch)>=20000:
                db.executemany('INSERT OR IGNORE INTO ing VALUES (?,?,?,?)',batch); db.commit(); batch.clear()
            if stats['source_drug_rows']%200000==0:
                print(f"Da doc {stats['source_drug_rows']:,} dong thuoc...",flush=True)
    if batch: db.executemany('INSERT OR IGNORE INTO ing VALUES (?,?,?,?)',batch)
    db.commit()
    return dict(stats)


def feature(pid,cid,rows,pairs):
    states=Counter(); ids=[]
    for key,state in rows:
        states[state]+=1
        if state=='DDINTER_MATCHED': ids.append(key[3:])
    n=sum(states.values()); matched=len(ids); pending=states['PENDING_RXNORM_QC']
    absent=n-matched-pending
    possible=matched*(matched-1)//2
    counts=Counter(); details=[]
    for a,b in combinations(sorted(ids),2):
        level=pairs.get((a,b))
        if level is not None:
            counts[level]+=1; details.append((pid,cid,a,b,level))
    documented=sum(counts.values()); full=matched==n
    # If no pair could be assessed, don't encode a missing observation as zero,
    # except when a fully mapped case genuinely has only one ingredient.
    observed=documented if possible or full else None
    f=dict(primaryid=pid,caseid=cid,ddi_n_candidate_components=n,
           ddi_n_rxnorm_unresolved=pending,ddi_n_verified_not_in_ddinter=absent,
           ddi_n_ddinter_ingredients=matched,ddi_ddinter_ingredient_coverage=round(matched/n,6),
           ddi_n_pairs_among_matched=possible,ddi_n_pairs_not_listed_among_matched=possible-documented,
           ddi_documented_pair_count=observed,ddi_documented_pair_count_full_mapping=documented if full else None,
           ddi_status='ALL_COMPONENTS_MATCHED_TO_DOWNLOAD' if full else 'PARTIAL_COVERAGE')
    for k in LEVELS: f['ddi_'+k.lower()+'_count']=counts[k] if observed is not None else None
    return f,details


def summarize(db,pairs,t):
    fields=['primaryid','caseid']+FEATURES
    db.execute('CREATE TABLE features(pid TEXT,cid TEXT,payload TEXT,PRIMARY KEY(pid,cid)) WITHOUT ROWID')
    with (t/'03_DDI_THEO_HO_SO.csv').open('w',encoding='utf-8-sig',newline='') as f, \
         (t/'04_CHI_TIET_CAP_DDI.csv').open('w',encoding='utf-8-sig',newline='') as g:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        d=csv.writer(g); d.writerow(['primaryid','caseid','DDInterID_A','DDInterID_B','Level'])
        batch=[]
        for (pid,cid),rows in groupby(db.execute('SELECT pid,cid,ikey,state FROM ing ORDER BY pid,cid,ikey'),key=lambda r:r[:2]):
            result,details=feature(pid,cid,((r[2],r[3]) for r in rows),pairs)
            w.writerow(result); d.writerows(details)
            batch.append((pid,cid,json.dumps(result,separators=(',',':'))))
            if len(batch)>=10000:
                db.executemany('INSERT INTO features VALUES (?,?,?)',batch); batch.clear()
        if batch: db.executemany('INSERT INTO features VALUES (?,?,?)',batch)
    db.commit()


def merge(db,baseline,dest):
    stats=Counter(); positive=0
    with baseline.open(encoding='utf-8-sig',newline='') as f,dest.open('w',encoding='utf-8-sig',newline='') as g:
        r=csv.DictReader(f); required={'primaryid','caseid','caseversion','fall_reported','age_years','sex','n_unique_meds'}
        if required-set(r.fieldnames or []): raise ValueError('File ML goc thieu cot.')
        if set(FEATURES)&set(r.fieldnames): raise ValueError('Hay dung file ML goc, chua ghep DDI.')
        w=csv.DictWriter(g,fieldnames=r.fieldnames+FEATURES); w.writeheader()
        for row in r:
            match=db.execute('SELECT payload FROM features WHERE pid=? AND cid=?',(row['primaryid'].strip(),row['caseid'].strip())).fetchone()
            if match:
                v=json.loads(match[0]); row.update({k:v[k] for k in FEATURES})
                positive+=int((v['ddi_documented_pair_count'] or 0)>0)
            else:
                row.update({k:None for k in FEATURES}); row['ddi_status']='NO_MEDICATION_RECORD'
            stats[row['ddi_status']]+=1; w.writerow(row)
    return dict(stats),positive


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,default=Path('results/rxnorm_catalog.csv'))
    p.add_argument('--rxnorm',type=Path,default=Path('RXNORM_KET_QUA/rxnorm_cache.csv'))
    p.add_argument('--ddinter',type=Path,default=Path('data_docs/DDI'))
    p.add_argument('--medications',type=Path,default=Path.home()/'Downloads'/'FAERS_2025_65plus_medications.csv')
    p.add_argument('--baseline',type=Path,default=Path.home()/'Downloads'/'baseline'/'FAERS_2025_65plus_ML.csv')
    p.add_argument('--out',type=Path,default=Path('results/ddi'))
    a=p.parse_args()
    for path in [a.catalog,a.rxnorm,a.medications,a.baseline]:
        if not path.is_file(): raise SystemExit(f'Khong tim thay: {path.resolve()}')
    names,pairs,conflicts,hashes,source_stats=load_ddinter(a.ddinter)
    cache,cache_hash=snapshot_cache(a.rxnorm); stamp=datetime.now(timezone.utc).isoformat()
    catalog=classify(a.catalog,cache,names); states=Counter(v['ddi_lookup_status'] for v in catalog.values())
    print('DDInter:',source_stats,flush=True); print('Danh muc:',dict(states),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ddi_work_',dir=a.out) as tmp:
        t=Path(tmp)
        fields=list(next(iter(catalog.values())))
        write_csv(t/'02_DANH_MUC_THUOC_DDI.csv',fields,catalog.values())
        write_csv(t/'06_DANH_SACH_CAN_KIEM_TRA.csv',fields,(v for v in catalog.values() if v['ddi_lookup_status']!='DDINTER_MATCHED'))
        with (t/'01_DDINTER_CAP_TUONG_TAC.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['DDInterID_A','Drug_A_names','DDInterID_B','Drug_B_names','Level','conflicting_source_levels'])
            byid=defaultdict(set)
            for name,ids in names.items():
                for id_ in ids: byid[id_].add(name)
            for (i,j),level in sorted(pairs.items()):
                w.writerow([i,' | '.join(sorted(byid[i])),j,' | '.join(sorted(byid[j])),level,' | '.join(sorted(conflicts.get((i,j),set())))])
        db=sqlite3.connect(t/'work.sqlite3')
        try:
            db.execute('PRAGMA synchronous=OFF'); db.execute('PRAGMA journal_mode=OFF')
            medstats=aggregate(db,a.medications,catalog); summarize(db,pairs,t)
            merged,positive=merge(db,a.baseline,t/'05_ML_GHEP_DDI.csv')
        finally: db.close()
        summary=dict(source='DDInter downloadable CSV subset',source_url='https://ddinter2.scbdd.com/download/',
            snapshot_utc=stamp,rxnorm_snapshot_sha256=cache_hash,ddinter_file_sha256=hashes,
            ddinter_source_statistics=source_stats,n_catalog_drug_names=len(catalog),
            n_catalog_queried=sum(k in cache for k in catalog),catalog_status_count=dict(states),
            baseline_rows=sum(merged.values()),baseline_rows_by_ddi_status=merged,
            baseline_rows_with_at_least_one_documented_pair=positive,**medstats,
            note='Exact names only. All reported ingredients, distinct DDInter IDs within primaryid+caseid. Counts are documented potential pairs in downloaded files, not observed interactions or proof of coadministration. Unlisted pairs are not confirmed absent. Full mapping is not full database coverage. Conflicts: highest known source severity. No target used in feature extraction. Raw ML rows preserved; apply original baseline filters before training. Partial counts depend on snapshot coverage.')
        (t/'07_THONG_KE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        for path in sorted(t.glob('*.csv')): path.replace(a.out/path.name)
        (t/'07_THONG_KE.json').replace(a.out/'07_THONG_KE.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('HOAN THANH SNAPSHOT DDI:',a.out.resolve(),flush=True)

if __name__=='__main__': main()
