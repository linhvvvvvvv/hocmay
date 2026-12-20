#!/usr/bin/env python3
"""N12 - count documented potential DDI pairs in the downloaded DrugBank files.
Run from project root. Uses current project's RxNorm snapshot; no label used.
Exact ingredient-name matches only. Missing pairs are not proven safe.
"""
import argparse
import csv
import hashlib
import io
import re
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations, groupby
from pathlib import Path

ACCEPT = {'RXNORM_MAPPED', 'MANUALLY_VERIFIED'}

def clean(s):
    return re.sub(r'\s+', ' ', (s or '').strip()).upper()


def checked_reader(file, required):
    r = csv.DictReader(file)
    missing = set(required) - set(r.fieldnames or [])
    if missing:
        raise ValueError(f'Thieu cot {sorted(missing)} trong {getattr(file, "name", "CSV")}')
    for row in r:
        if None in row or any(row[k] is None for k in required):
            raise ValueError('CSV co dong khong du cot; kiem tra file dau vao.')
        yield row


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def snapshot_cache(path):
    # RxNorm ghi append va flush tung dong. Doc mot snapshot, bo dong cuoi dang ghi neu co.
    with path.open('rb') as f:
        data = f.read()
    if not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n')+1]
    if not data:
        raise ValueError('Cache chua co header hoac chua ghi xong.')
    cache = {}
    for row in checked_reader(io.StringIO(data.decode('utf-8-sig'), newline=''),
                              ['ingredient_provisional', 'ingredient_verified', 'mapping_status']):
        key = clean(row['ingredient_provisional'])
        if key:
            cache[key] = row
    return cache, hashlib.sha256(data).hexdigest()




FEATURES = ['ddi_n_candidate_components', 'ddi_n_rxnorm_unresolved',
            'ddi_n_verified_not_in_drugbank', 'ddi_n_drugbank_ingredients',
            'ddi_drugbank_ingredient_coverage', 'ddi_n_pairs_among_matched',
            'ddi_n_pairs_not_listed_among_matched', 'ddi_documented_pair_count',
            'ddi_documented_pair_count_full_mapping', 'ddi_status']


def load_drugbank(path):
    names, types, stats = defaultdict(set), defaultdict(set), Counter()
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in checked_reader(f, ['drug1_id','drug2_id','drug1_name','drug2_name','interaction_type']):
            stats['source_rows'] += 1
            a,b = clean(row['drug1_id']),clean(row['drug2_id'])
            na,nb = clean(row['drug1_name']),clean(row['drug2_name'])
            typ = row['interaction_type'].strip()
            if not all([a,b,na,nb]):
                raise ValueError(f'Dong DrugBank khong hop le: {row}')
            names[na].add(a); names[nb].add(b)
            if a == b:
                stats['self_pair_rows_excluded'] += 1
                continue
            types[tuple(sorted((a,b)))].add(typ or 'UNSPECIFIED')
    if not types:
        raise ValueError('File DrugBank rong.')
    pairs = {k:' | '.join(sorted(v)) for k,v in types.items()}
    conflicts = {k:v for k,v in types.items() if len(v)>1}
    stats.update(unique_pairs=len(pairs), unique_names=len(names),
                 unique_ids=len(set().union(*names.values())),
                 ambiguous_names=sum(len(v)>1 for v in names.values()),
                 pairs_with_multiple_interaction_types=len(conflicts))
    return names,pairs,conflicts,{path.name:hashlib.sha256(path.read_bytes()).hexdigest()},dict(stats)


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
                state='DRUGBANK_MATCHED'; ddi_id=next(iter(ids))
            elif len(ids)>1:
                state='DRUGBANK_AMBIGUOUS_NAME'
            else:
                state='NOT_LISTED_IN_DRUGBANK_DOWNLOAD'
            result[raw]=dict(ingredient_provisional=raw,ingredient_verified=ing,
                mapping_status=status,drugbank_id=ddi_id,ddi_lookup_status=state,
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
                if state=='DRUGBANK_MATCHED': key='ID:'+hit['drugbank_id']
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
        if state=='DRUGBANK_MATCHED': ids.append(key[3:])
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
           ddi_n_rxnorm_unresolved=pending,ddi_n_verified_not_in_drugbank=absent,
           ddi_n_drugbank_ingredients=matched,ddi_drugbank_ingredient_coverage=round(matched/n,6),
           ddi_n_pairs_among_matched=possible,ddi_n_pairs_not_listed_among_matched=possible-documented,
           ddi_documented_pair_count=observed,ddi_documented_pair_count_full_mapping=documented if full else None,
           ddi_status='ALL_COMPONENTS_MATCHED_TO_DOWNLOAD' if full else 'PARTIAL_COVERAGE')
    return f,details


def summarize(db,pairs,t):
    fields=['primaryid','caseid']+FEATURES
    db.execute('CREATE TABLE features(pid TEXT,cid TEXT,payload TEXT,PRIMARY KEY(pid,cid)) WITHOUT ROWID')
    with (t/'03_DDI_THEO_HO_SO.csv').open('w',encoding='utf-8-sig',newline='') as f, \
         (t/'04_CHI_TIET_CAP_DDI.csv').open('w',encoding='utf-8-sig',newline='') as g:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        d=csv.writer(g); d.writerow(['primaryid','caseid','drug1_id','drug2_id','interaction_types'])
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
    p.add_argument('--drugbank',type=Path,default=Path('data_docs/DDI_data.csv'))
    p.add_argument('--medications',type=Path,default=Path.home()/'Downloads'/'FAERS_2025_65plus_medications.csv')
    p.add_argument('--baseline',type=Path,default=Path.home()/'Downloads'/'baseline'/'FAERS_2025_65plus_ML.csv')
    p.add_argument('--out',type=Path,default=Path('results/drugbank'))
    a=p.parse_args()
    for path in [a.catalog,a.rxnorm,a.medications,a.baseline,a.drugbank]:
        if not path.is_file(): raise SystemExit(f'Khong tim thay: {path.resolve()}')
    names,pairs,conflicts,hashes,source_stats=load_drugbank(a.drugbank)
    cache,cache_hash=snapshot_cache(a.rxnorm); stamp=datetime.now(timezone.utc).isoformat()
    catalog=classify(a.catalog,cache,names); states=Counter(v['ddi_lookup_status'] for v in catalog.values())
    matched = [v for v in catalog.values() if v['ddi_lookup_status']=='DRUGBANK_MATCHED']
    verified = {v['ingredient_verified'] for v in catalog.values()
                if v['mapping_status'] in ACCEPT and v['ingredient_verified'] and '|' not in v['ingredient_verified']}
    def occurrences(rows):
        return sum(int(v['so_luot_xuat_hien'] or 0) for v in rows)
    print('DrugBank:',source_stats,flush=True); print('Danh muc:',dict(states),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ddi_work_',dir=a.out) as tmp:
        t=Path(tmp)
        fields=list(next(iter(catalog.values())))
        write_csv(t/'02_DANH_MUC_THUOC_DDI.csv',fields,catalog.values())
        write_csv(t/'06_DANH_SACH_CAN_KIEM_TRA.csv',fields,(v for v in catalog.values() if v['ddi_lookup_status']!='DRUGBANK_MATCHED'))
        with (t/'01_DRUGBANK_CAP_TUONG_TAC.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['drug1_id','drug1_names','drug2_id','drug2_names','interaction_types','multiple_source_types'])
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
        summary=dict(source='DrugBank 5.1 extract, Hui Yu (2020), DDI_data.csv',source_url='https://data.mendeley.com/datasets/md5czfsfnd/1',
            snapshot_utc=stamp,rxnorm_snapshot_sha256=cache_hash,drugbank_file_sha256=hashes,
            drugbank_source_statistics=source_stats,n_catalog_drug_names=len(catalog),
            n_catalog_queried=sum(k in cache for k in catalog),catalog_status_count=dict(states),
            unique_verified_names=len(verified),
            matched_unique_names=len({v['ingredient_verified'] for v in matched}),
            matched_catalog_occurrences=occurrences(matched),
            total_catalog_occurrences=occurrences(catalog.values()),
            baseline_rows=sum(merged.values()),baseline_rows_by_ddi_status=merged,
            baseline_rows_with_at_least_one_documented_pair=positive,**medstats,
            note='Exact names only. All reported ingredients, distinct DrugBank IDs within primaryid+caseid. Counts are documented potential pairs in downloaded files, not observed interactions or proof of coadministration. Unlisted pairs are not confirmed absent. Full mapping is not full database coverage. Interaction types are retained as text; no severity inferred.  No target used in feature extraction. Raw ML rows preserved; apply original baseline filters before training. Partial counts depend on snapshot coverage.')
        (t/'07_THONG_KE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        for path in sorted(t.glob('*.csv')): path.replace(a.out/path.name)
        (t/'07_THONG_KE.json').replace(a.out/'07_THONG_KE.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('HOAN THANH SNAPSHOT DDI:',a.out.resolve(),flush=True)

if __name__=='__main__': main()
