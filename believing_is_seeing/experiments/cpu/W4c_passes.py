# W4c_passes: baseline margin per item in the September Qwen, NaturalBench and steering passes (CPU, reads cached files only)


import os, glob, json, time, numpy as np, pandas as pd
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
L = [
    '===== W4c: baseline margin per item in the September Qwen, NaturalBench and steering passes against a reference pass ====='
]


def mt(p):
    return (
        time.strftime('%Y-%m-%d %H:%M', time.gmtime(os.path.getmtime(p)))
        if os.path.exists(p)
        else 'missing'
    )


IDS = ('uid', 'item_id', 'id', 'qid', 'pair_id', 'idx', 'index')
VALS = ('gap', 'margin', 'g_clean', 'lens_gap', 'gap_clean', 'base_gap')
BASE = (
    ('arm', 'baseline'),
    ('arm', 'clean'),
    ('arm', 'base'),
    ('arm', 'none'),
    ('cond', 'clean'),
    ('cond', 'baseline'),
    ('family', 'clean'),
    ('edit', 'clean'),
    ('edit', 'none'),
    ('condition', 'clean'),
    ('condition', 'baseline'),
)


def describe(f):
    try:
        d = pd.read_parquet(f)
        s = f'  FILE {os.path.basename(f)} ({mt(f)}): {len(d)} rows; columns {list(d.columns)[:28]}'
        for c in ('arm', 'cond', 'family', 'edit', 'condition', 'split', 'source', 'kind'):
            if c in d.columns:
                s += f'; {c} values {sorted(map(str, d[c].dropna().unique()))[:14]}'
        for c in ('rho', 'alpha', 'gamma', 'scale', 'strength'):
            if c in d.columns:
                s += f'; {c} values {sorted(d[c].dropna().unique())[:10]}'
        L.append(s)
        return d
    except Exception as e:
        L.append(f'  FILE {os.path.basename(f)}: {type(e).__name__}: {str(e)[:100]}')
        return None


def baseline(d):
    """Baseline value per item, or None. Returns (series, description)."""
    if d is None:
        return None, 'unreadable'
    if 'error' in d.columns:
        d = d[d.error.isna()]
    ids = [c for c in IDS if c in d.columns]
    vals = [c for c in VALS if c in d.columns]
    if not ids or not vals:
        return None, f'no id or value column (ids {ids}, values {vals})'
    idc = ids if 'image_idx' not in d.columns else ids + ['image_idx']
    for col, val in BASE:
        if col in d.columns and (d[col].astype(str) == val).any():
            b = d[d[col].astype(str) == val]
            for z in ('rho', 'alpha', 'gamma', 'scale', 'strength'):
                if z in b.columns and (b[z] == 0).any():
                    b = b[b[z] == 0]
            return (
                b.drop_duplicates(idc).set_index(idc)[vals[0]].astype(float),
                f'{col}={val}, value {vals[0]}, key {idc}',
            )
    for z in ('rho', 'alpha', 'gamma', 'strength'):
        if z in d.columns and (d[z] == 0).any():
            b = d[d[z] == 0]
            return (
                b.drop_duplicates(idc).set_index(idc)[vals[0]].astype(float),
                f'{z}=0, value {vals[0]}, key {idc}',
            )
    if 'g_clean' in d.columns:
        return d.drop_duplicates(idc).set_index(idc)['g_clean'].astype(float), f'g_clean, key {idc}'
    return None, 'no baseline arm found'


def cmp(name, x, y):
    try:
        c = x.index.intersection(y.index)
        if len(c) < 5:
            L.append(
                f'  CMP {name}: only {len(c)} common items (index names {x.index.names} vs {y.index.names})'
            )
            return
        a, b = x.loc[c].to_numpy(float), y.loc[c].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        L.append(
            f'  CMP {name}: n {len(a)}; first mean {a.mean():+.3f} (share > 0 {(a > 0).mean():.3f}); second mean {b.mean():+.3f} (share > 0 {(b > 0).mean():.3f}); mean |difference| {np.abs(a - b).mean():.3f}; correlation {np.corrcoef(a, b)[0, 1]:.4f}'
        )
    except Exception as e:
        L.append(f'  CMP {name}: {type(e).__name__}: {str(e)[:120]}')


def block(title, pats, ref=None):
    L.append(f'--- {title}')
    files = sorted({f for p in pats for f in glob.glob(p)})
    S = {}
    for f in files:
        d = describe(f)
        b, how = baseline(d)
        bn = os.path.basename(f)
        if b is None:
            L.append(f'    no baseline: {how}')
            continue
        L.append(
            f'    baseline: {how}; n {len(b)}; mean {b.mean():+.3f}; share > 0 {(b > 0).mean():.3f}'
        )
        S[bn] = b
    names = sorted(S)
    if ref is not None:
        for n in names:
            cmp(f'{n} vs reference', S[n], ref)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cmp(f'{names[i]} vs {names[j]}', S[names[i]], S[names[j]])


# 1. Qwen2.5-VL: the September per-model passes against the November common-protocol run
try:
    o = pd.read_parquet(f'{XA}/objrest_x_qwen25vl7b_x.parquet')
    o = o[o.error.isna()] if 'error' in o.columns else o
    ref = o.drop_duplicates('uid').set_index(['uid'])['g_clean'].astype(float)
    L.append(
        f'reference Qwen2.5-VL (November common protocol, objrest_x_qwen25vl7b_x g_clean): n {len(ref)}, mean {ref.mean():+.3f}, share > 0 {(ref > 0).mean():.3f}'
    )
except Exception as e:
    ref = None
    L.append(f'reference Qwen failed: {type(e).__name__}: {str(e)[:120]}')
block(
    'Qwen2.5-VL September passes (P2_qwen_*, any *qwen* file in data)',
    [f'{CACHE}/*qwen*.parquet', f'{CACHE}/P2_*.parquet'],
    ref,
)
# 2. NaturalBench: N_natural and P3_lever (Sept 24) against the J passes (Sept 23), per model tag
for tag in ('nextm7b', 'llava15', 'bakllava'):
    block(
        f'NaturalBench passes, {tag}',
        [
            f'{CACHE}/J_*{tag}*.parquet',
            f'{CACHE}/N_natural*{tag}*.parquet',
            f'{CACHE}/P3_*{tag}*.parquet',
            f'{CACHE}/naturalbench*{tag}*.parquet',
            f'{CACHE}/nb_*{tag}*.parquet',
        ],
    )
# 3. WHOOPS steering (Sept 16) against the localized pass, per model tag, on the common items and by source
for tag in ('nextm7b', 'llava15', 'bakllava'):
    try:
        b = pd.read_parquet(f'{CACHE}/localized_v1_{tag}.parquet')
        b = b[b.error.isna()]
        bc = b[b.family == 'clean'].drop_duplicates('uid').set_index(['uid']).gap.astype(float)
    except Exception as e:
        bc = None
        L.append(f'localized {tag} failed: {str(e)[:100]}')
    block(
        f'steering passes, {tag}',
        [f'{CACHE}/steer*{tag}*.parquet', f'{CACHE}/H_*{tag}*.parquet'],
        bc,
    )
# report texts of the passes in question (first 12 lines each), for the settings they print
for pat in (
    'report_P2_qwen*.txt',
    'report_N_natural*.txt',
    'report_P3_lever*.txt',
    'report_J_intervene*.txt',
    'report_steer*.txt',
):
    for f in sorted(glob.glob(f'{CACHE}/{pat}'))[:6]:
        try:
            L.append(f'--- {os.path.basename(f)} ({mt(f)})')
            L += ['    ' + x[:230] for x in open(f).read().split('\n')[:12]]
        except Exception as e:
            L.append(f'    {type(e).__name__}')
open(f'{CACHE}/runs/util/report_W4c_passes.txt', 'w').write('\n'.join(L))
print('\n'.join(L), flush=True)
