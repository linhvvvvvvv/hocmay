#!/usr/bin/env python3
"""N12: tinh GerABS_2018 tu bang diem duong Table 4, cache RxNorm va FAERS goc.
Khong sua code hay ket qua ACB 2012. Cac muc phu thuoc duong dung de QC.
Khong co trong bang diem duong khong dong nghia da xac minh 0 diem.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SOURCE = 'Kiesel et al. - German anticholinergic burden score 2018, positive list Table 4'
URL = 'https://doi.org/10.1186/s12877-018-0929-6'
EXPECTED = {1: 104, 2: 18, 3: 29}
ACCEPT = {'RXNORM_MAPPED', 'MANUALLY_VERIFIED'}
FEATURES = ['gerabs_2018_total', 'gerabs_2018_partial_sum', 'gerabs_n_listed',
            'gerabs_n_not_listed', 'gerabs_n_pending', 'gerabs_n_ingredients',
            'gerabs_rxnorm_coverage', 'gerabs_score1_count', 'gerabs_score2_count',
            'gerabs_score3_count', 'gerabs_n_route_qc', 'gerabs_status']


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


def load_scale(path):
    lookup = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in checked_reader(f, ['ingredient','score','route_note']):
            name = clean(r['ingredient']); score = int(r['score']); route = clean(r['route_note'])
            if not name or name in lookup or score not in (1,2,3):
                raise ValueError(f'Bang diem khong hop le: {r}')
            lookup[name] = (score, route)
    if dict(Counter(v[0] for v in lookup.values())) != EXPECTED:
        raise ValueError(f'So muc theo diem khong khop: {path}')
    return lookup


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


def classify(catalog_path, cache, lookup):
    catalog = {}
    with catalog_path.open(encoding='utf-8-sig', newline='') as f:
        for row in checked_reader(f, ['ingredient_provisional']):
            name = clean(row['ingredient_provisional'])
            if not name:
                continue
            hit = cache.get(name, {})
            status = clean(hit.get('mapping_status')) or 'NOT_QUERIED'
            verified = clean(hit.get('ingredient_verified'))
            score = None
            ref_score = None
            route = ''
            state = 'PENDING_RXNORM_QC'
            if status in ACCEPT and verified and '|' not in verified:
                entry = lookup.get(verified)
                if entry:
                    ref_score, route = entry
                    if route:
                        state = 'ROUTE_QC'
                    else:
                        score = ref_score
                        state = 'ACB_LISTED'
                else:
                    state = 'NOT_LISTED_IN_GerABS_2018'
            catalog[name] = dict(ingredient_provisional=name,
                so_luot_xuat_hien=row.get('so_luot_xuat_hien',''),
                ingredient_verified=verified, rxnorm_rxcui=hit.get('rxnorm_rxcui',''),
                mapping_status=status, GerABS_2018=score, reference_score=ref_score, route_note=route, gerabs_lookup_status=state,
                rxnorm_notes=hit.get('rxnorm_notes',''))
    if not catalog:
        raise ValueError('Danh muc rong.')
    return catalog


def aggregate(db, med_path, catalog):
    db.execute('CREATE TABLE ing(pid TEXT, cid TEXT, ikey TEXT, state TEXT, score INTEGER, PRIMARY KEY(pid,cid,ikey)) WITHOUT ROWID')
    batch = []
    count = missing_id = missing_name = absent = 0
    with med_path.open(encoding='utf-8-sig', newline='') as f:
        for row in checked_reader(f, ['primaryid','caseid','prod_ai_reported','drugname_reported']):
            count += 1
            pid, cid = row['primaryid'].strip(), row['caseid'].strip()
            if not pid or not cid:
                missing_id += 1
                continue
            raw = clean(row['prod_ai_reported'])
            parts = {clean(x) for x in raw.split('\\') if clean(x)} if raw else {clean(row['drugname_reported'])}
            for name in parts or {''}:
                if not name:
                    missing_name += 1
                hit = catalog.get(name)
                if not hit and name:
                    absent += 1
                if hit and hit['gerabs_lookup_status'] != 'PENDING_RXNORM_QC':
                    key, state, score = 'IN:' + hit['ingredient_verified'], hit['gerabs_lookup_status'], hit['GerABS_2018']
                else:
                    key, state, score = 'UNRESOLVED:' + (name or '<MISSING_NAME>'), 'PENDING_RXNORM_QC', None
                batch.append((pid,cid,key,state,score))
            if len(batch) >= 20000:
                db.executemany('INSERT OR IGNORE INTO ing VALUES (?,?,?,?,?)', batch)
                db.commit(); batch.clear()
            if count % 200000 == 0:
                print(f'Da doc {count:,} dong thuoc...', flush=True)
    if batch:
        db.executemany('INSERT OR IGNORE INTO ing VALUES (?,?,?,?,?)', batch)
    db.commit()
    db.execute('''CREATE TABLE features AS SELECT pid,cid,COUNT(*) n_total,
        SUM(state='ACB_LISTED') n_listed, SUM(state='NOT_LISTED_IN_GerABS_2018') n_not_listed,
        SUM(state='PENDING_RXNORM_QC') n_pending, SUM(COALESCE(score,0)) subtotal,
        SUM(CASE WHEN score=1 THEN 1 ELSE 0 END) n1,
        SUM(CASE WHEN score=2 THEN 1 ELSE 0 END) n2,
        SUM(CASE WHEN score=3 THEN 1 ELSE 0 END) n3, SUM(state='ROUTE_QC') n_route FROM ing GROUP BY pid,cid''')
    db.execute('CREATE UNIQUE INDEX feature_key ON features(pid,cid)')
    return dict(source_drug_rows=count, medication_rows_missing_id=missing_id,
                components_missing_name=missing_name, components_not_in_catalog=absent)


def feature(row):
    pid,cid,n,l,nl,pending,subtotal,n1,n2,n3,n_route = row
    return dict(primaryid=pid,caseid=cid,gerabs_2018_total=subtotal if pending == 0 and n_route == 0 else None,
        gerabs_2018_partial_sum=subtotal,gerabs_n_listed=l,gerabs_n_not_listed=nl,gerabs_n_pending=pending,
        gerabs_n_ingredients=n,gerabs_rxnorm_coverage=round((l+nl+n_route)/n,6),
        gerabs_score1_count=n1,gerabs_score2_count=n2,gerabs_score3_count=n3,
        gerabs_n_route_qc=n_route, gerabs_status='PARTIAL_UNRESOLVED' if pending or n_route else 'FULLY_MAPPED_TO_ACB_SCALE')


def merge(db, baseline, dest):
    stats = Counter()
    with baseline.open(encoding='utf-8-sig', newline='') as f, dest.open('w',encoding='utf-8-sig',newline='') as g:
        r = csv.DictReader(f)
        required = {'primaryid','caseid','caseversion','age_years','sex','n_unique_meds','fall_reported'}
        if required - set(r.fieldnames or []):
            raise ValueError('Baseline thieu cot: ' + str(required-set(r.fieldnames or [])))
        if set(FEATURES) & set(r.fieldnames):
            raise ValueError('Can dung file ML goc chua co cot ACB.')
        w = csv.DictWriter(g,fieldnames=r.fieldnames+FEATURES)
        w.writeheader()
        for row in r:
            match = db.execute('SELECT * FROM features WHERE pid=? AND cid=?',
                (row['primaryid'].strip(),row['caseid'].strip())).fetchone()
            if match:
                a = feature(match)
                row.update({k:a[k] for k in FEATURES})
            else:
                row.update({k:None for k in FEATURES})
                row['gerabs_status']='NO_MEDICATION_RECORD'
            stats[row['gerabs_status']] += 1
            w.writerow(row)
    return dict(stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,default=Path('results/rxnorm_catalog.csv'))
    p.add_argument('--rxnorm',type=Path,default=Path('RXNORM_KET_QUA/rxnorm_cache.csv'))
    p.add_argument('--table',type=Path,default=Path('data_docs/doi_chieu_nguon/GerABS_2018_positive.csv'))
    p.add_argument('--medications',type=Path,default=Path.home()/'Downloads'/'FAERS_2025_65plus_medications.csv')
    p.add_argument('--baseline',type=Path,default=Path.home()/'Downloads'/'baseline'/'FAERS_2025_65plus_ML.csv')
    p.add_argument('--out',type=Path,default=Path('results/gerabs'))
    a=p.parse_args()
    for path in [a.catalog,a.rxnorm,a.table,a.medications,a.baseline]:
        if not path.is_file():
            raise SystemExit(f'Khong tim thay file: {path.resolve()}')
    lookup=load_scale(a.table)
    cache,cache_hash=snapshot_cache(a.rxnorm)
    stamp=datetime.now(timezone.utc).isoformat()
    catalog=classify(a.catalog,cache,lookup)
    counts=Counter(v['gerabs_lookup_status'] for v in catalog.values())
    queried=sum(k in cache for k in catalog)
    hits=[v for v in catalog.values() if v['reference_score'] is not None]
    scored=[v for v in hits if not v['route_note']]
    def freq(rows):
        try:
            return sum(int(v['so_luot_xuat_hien']) for v in rows)
        except (ValueError, TypeError):
            return None
    eligible=[v for v in catalog.values() if v['gerabs_lookup_status']!='PENDING_RXNORM_QC']
    match_stats=dict(unique_verified_names=len({v['ingredient_verified'] for v in eligible}),
        matched_unique_names=len({v['ingredient_verified'] for v in hits}),
        matched_catalog_occurrences=freq(hits), matched_raw_names=len(hits),
        eligible_catalog_occurrences=freq(eligible), total_catalog_occurrences=freq(catalog.values()),
        scored_unique_names=len({v['ingredient_verified'] for v in scored}),
        route_qc_unique_names=len({v['ingredient_verified'] for v in hits if v['route_note']}))
    print(f'GerABS_2018 table: {len(lookup)} ten; RxNorm snapshot: {queried:,}/{len(catalog):,} ten da tra.',flush=True)
    print('Trang thai danh muc:',dict(counts),flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    # Moi lan chay tinh lai tu dau; file cu chi duoc thay khi xu ly thanh cong.
    with tempfile.TemporaryDirectory(prefix='gerabs_work_',dir=a.out) as temp:
        t=Path(temp)
        fields=list(next(iter(catalog.values())))
        write_csv(t/'02_DANH_MUC_THUOC_CO_GerABS_2018.csv',fields,catalog.values())
        write_csv(t/'06_DANH_SACH_CAN_KIEM_TRA.csv',fields,(v for v in catalog.values() if v['gerabs_lookup_status']!='ACB_LISTED'))
        db=sqlite3.connect(t/'work.sqlite3')
        try:
            db.execute('PRAGMA synchronous=OFF')
            db.execute('PRAGMA journal_mode=OFF')
            stats=aggregate(db,a.medications,catalog)
            write_csv(t/'03_GerABS_2018_THEO_HO_SO.csv',['primaryid','caseid']+FEATURES,
                      (feature(r) for r in db.execute('SELECT * FROM features ORDER BY pid,cid')))
            with (t/'04_CHI_TIET_THUOC_GerABS_2018_CO_DIEM.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f); w.writerow(['primaryid','caseid','ingredient_verified','GerABS_2018'])
                w.writerows(db.execute("SELECT pid,cid,SUBSTR(ikey,4),score FROM ing WHERE state='ACB_LISTED' ORDER BY pid,cid,ikey"))
            merged=merge(db,a.baseline,t/'05_ML_GHEP_GerABS_2018.csv')
        finally:
            db.close()
        summary=dict(source=SOURCE,source_url=URL,snapshot_utc=stamp,rxnorm_snapshot_sha256=cache_hash,
            table_sha256=hashlib.sha256(a.table.read_bytes()).hexdigest(),
            n_gerabs_table_ingredients=len(lookup),n_catalog_drug_names=len(catalog),n_catalog_queried=queried,
            catalog_status_count=dict(counts),rxnorm_mapping_status_count=dict(Counter(v['mapping_status'] for v in catalog.values())),
            baseline_rows_by_gerabs_status=merged,baseline_rows=sum(merged.values()),**stats,**match_stats,
            note='Exact generic-name matching; synonyms, combination products and ambiguous mappings require QC. Positive-list convention: NOT_LISTED contributes no points, not an explicit zero rating or proof of no anticholinergic activity. Route-specific entries are held for QC and excluded from partial score; unresolved names or route QC leave total blank. Catalogue match frequencies include route-QC names and count component occurrences, not patients. All reported drugs included, deduplicated by verified ingredient within primaryid+caseid. Baseline rows preserved without retraining. Snapshot may be incomplete; not a final clinical exposure measure.')
        (t/'07_THONG_KE.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        # Summary last: indicates the completed snapshot.
        for path in sorted(t.glob('*.csv')):
            path.replace(a.out/path.name)
        (t/'07_THONG_KE.json').replace(a.out/'07_THONG_KE.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('HOAN THANH SNAPSHOT GerABS_2018:',a.out.resolve(),flush=True)

if __name__=='__main__':
    main()
