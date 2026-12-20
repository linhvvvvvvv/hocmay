"""Evaluate frozen FAERS baseline test predictions; no training or recalibration.
Run: python danh_gia_baseline.py path/to/du_doan_test.csv
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.optimize import minimize
from scipy.special import expit, logit


def metrics(y, p):
    return np.array([roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p)])


def calibration_params(y, p):
    # Diagnostic estimates on the frozen test set, NOT a fitted model for deployment.
    x = logit(np.clip(p, 1e-8, 1 - 1e-8))
    def fit(z, offset, start):
        def loss(b):
            eta = offset + z @ b
            return np.mean(np.logaddexp(0, eta) - y * eta)
        def grad(b):
            return z.T @ (expit(offset + z @ b) - y) / len(y)
        r = minimize(loss, start, jac=grad, method='BFGS', options={'gtol': 1e-9})
        if not r.success and np.linalg.norm(grad(r.x)) > 1e-7:
            return None
        return r.x.tolist()
    a = fit(np.ones((len(y), 1)), x, [0.])
    b = fit(np.column_stack([np.ones(len(y)), x]), np.zeros(len(y)), [0., 1.]) if np.std(x) > 1e-10 else None
    return {'calibration_intercept_offset': a[0] if a is not None else None,
            'calibration_slope': b[1] if b is not None else None,
            'joint_intercept': b[0] if b is not None else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv', type=Path)
    ap.add_argument('--out', type=Path, default=Path('ket_qua_danh_gia_baseline'))
    ap.add_argument('--n-bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    if args.n_bootstrap < 2:
        ap.error('--n-bootstrap must be >= 2')
    d = pd.read_csv(args.csv, dtype={'caseid': str})
    cols = ['caseid', 'y_true', 'prob_fall_reported']
    if not set(cols).issubset(d.columns):
        raise SystemExit(f'Missing required columns. Found: {list(d.columns)}')
    if d[cols].isna().any().any() or d.caseid.str.strip().eq('').any() or d.caseid.duplicated().any():
        raise SystemExit('Missing values or duplicate caseid. Check original predictions; no rows were dropped.')
    y = pd.to_numeric(d.y_true, errors='raise').to_numpy()
    p = pd.to_numeric(d.prob_fall_reported, errors='raise').to_numpy(dtype=float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise SystemExit('Expected binary labels with both classes and finite probabilities in [0,1].')
    y = y.astype(int)
    n = len(y)
    point = metrics(y, p)
    rng = np.random.default_rng(args.seed)
    estimates = []
    for i in range(args.n_bootstrap):
        ix = rng.integers(0, n, size=n)
        if np.unique(y[ix]).size == 2:
            estimates.append(metrics(y[ix], p[ix]))
        if (i+1) % 100 == 0:
            print(f'Bootstrap {i+1}/{args.n_bootstrap}', flush=True)
    if len(estimates) < 2:
        raise SystemExit('Too few valid bootstrap samples.')
    ci = np.percentile(estimates, [2.5, 97.5], axis=0)
    prevalence = float(y.mean())
    result = {'input_file': args.csv.name, 'n_test': n, 'n_fall': int(y.sum()), 'prevalence': prevalence,
              'mean_predicted_probability': float(p.mean()), 'reference_ap_prevalence': prevalence,
              'reference_brier_constant_test_prevalence_descriptive': prevalence * (1-prevalence),
              'bootstrap_requested': args.n_bootstrap, 'bootstrap_valid': len(estimates), 'seed': args.seed,
              'ci_method': 'case-level nonparametric percentile bootstrap; frozen test predictions; conditional on fitted model',
              'metrics': {k: {'value': float(point[j]), 'ci95': [float(ci[0,j]), float(ci[1,j])]} for j,k in enumerate(['roc_auc','average_precision','brier_score'])},
              'calibration_diagnostics': calibration_params(y,p)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'baseline_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    # Quantile bins with ties kept together, actual bin count may be below ten.
    if np.unique(p).size == 1:
        bin_id = np.zeros(n, dtype=int)
    else:
        bin_id = pd.qcut(p, q=10, labels=False, duplicates='drop')
        if pd.isna(bin_id).all():
            bin_id = np.zeros(n, dtype=int)
    tab = pd.DataFrame({'bin':bin_id,'y':y,'p':p}).groupby('bin', observed=True).agg(n=('y','size'), n_fall=('y','sum'), mean_predicted=('p','mean'), observed_fraction=('y','mean')).reset_index()
    tab.to_csv(args.out/'calibration_bins.csv', index=False)
    fig, ax = plt.subplots(figsize=(6,6))
    lim = max(0.05, min(1., 1.1 * max(tab.mean_predicted.max(), tab.observed_fraction.max())))
    ax.plot([0,lim],[0,lim], '--', label='Perfect calibration')
    ax.plot(tab.mean_predicted, tab.observed_fraction, 'o-', label='Baseline (quantile bins)')
    ax.set(xlim=(0,lim),ylim=(0,lim), xlabel='Mean predicted probability',ylabel='Observed FALL fraction',title='Baseline calibration — FAERS test reports')
    ax.set_aspect('equal', adjustable='box'); ax.legend(); fig.tight_layout()
    fig.savefig(args.out/'calibration_curve.png', dpi=180); plt.close(fig)
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f'Outputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()
