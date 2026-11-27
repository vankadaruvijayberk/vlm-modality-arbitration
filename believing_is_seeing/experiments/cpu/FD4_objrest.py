# FD4_objrest: figure data for the object-versus-rest figure (CPU, reads cached files only)


import os, glob, json, time, itertools, numpy as np, pandas as pd
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
L = [
    '===== FD4: figure data for the object-versus-rest figure of the supplement (localized pass and matched-region reruns) ====='
]
OUT = {'localized': {}, 'matched': {}}
rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return [float('nan')] * 3
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


for tag in ('nextm7b', 'llava15', 'bakllava'):
    try:
        d = pd.read_parquet(f'{CACHE}/localized_v1_{tag}.parquet')
        L.append(f'--- localized_v1_{tag}: {len(d)} rows; columns {list(d.columns)}')
        if 'error' in d.columns:
            d = d[d.error.isna()]
        cats = [
            c
            for c in d.columns
            if c not in ('uid', 'error', 'gap')
            and d[c].nunique(dropna=False) <= 40
            and not pd.api.types.is_float_dtype(d[c])
        ]
        nums = [
            c
            for c in d.columns
            if pd.api.types.is_float_dtype(d[c]) and c != 'gap' and d[c].nunique() <= 12
        ]
        for c in cats + nums:
            L.append(f'    {c}: {sorted(map(str, d[c].dropna().unique()))[:40]}')
        src = None
        if 'source' not in d.columns:
            try:
                o = pd.read_parquet(f'{CACHE}/outcomes_v7_{tag}.parquet')[
                    ['uid', 'source', 'prior_valid_maxsum']
                ].drop_duplicates('uid')
                d = d.merge(o, on='uid', how='left')
                src = 'merged from outcomes_v7'
            except Exception as e:
                L.append(f'    source merge failed: {str(e)[:80]}')
        clean = d[d.family == 'clean'].drop_duplicates('uid').set_index('uid').gap.astype(float)
        keys = [
            c
            for c in (
                'family',
                'region',
                'where',
                'target',
                'level',
                'strength',
                'scale',
                'arm',
                'cond',
            )
            if c in d.columns and c != 'source'
        ]
        keys += [c for c in nums if c not in keys]
        L.append(
            f'    grouping keys {keys}; source {src or ("column" if "source" in d.columns else "none")}; clean n {len(clean)}'
        )
        res = []
        e = d[d.family != 'clean']
        for sname, es in [('all', e)] + (
            [(s, g) for s, g in e.groupby('source')] if 'source' in e.columns else []
        ):
            for pv in ((False, True) if 'prior_valid_maxsum' in es.columns else (False,)):
                ee = es[es.prior_valid_maxsum == True] if pv else es
                for k, g in ee.groupby(keys, dropna=False):
                    g = g.drop_duplicates('uid').set_index('uid')
                    c = g.index.intersection(clean.index)
                    sh = g.loc[c, 'gap'].astype(float) - clean.loc[c]
                    m, lo, hi = boot(sh.to_numpy())
                    res.append(
                        dict(
                            source=sname,
                            prior_valid=pv,
                            key=[str(x) for x in (k if isinstance(k, tuple) else (k,))],
                            n=int(len(c)),
                            mean=m,
                            lo=lo,
                            hi=hi,
                        )
                    )
        OUT['localized'][tag] = dict(keys=keys, rows=res)
        L.append(f'    {len(res)} summary rows')
        for r in res:
            if r['source'] in ('all', 'whoops_aha') and not r['prior_valid']:
                L.append(
                    f"    {r['source']} {r['key']} n {r['n']} shift {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
                )
    except Exception as ex:
        L.append(f'--- localized_v1_{tag}: FAILED {type(ex).__name__}: {str(ex)[:200]}')
for tag, f in (
    ('nextm7b', 'P1r_matchedregion_nextm7b'),
    ('llava15', 'P1r_matchedregion_llava15'),
    ('bakllava', 'P1_matchedregion_bakllava'),
):
    try:
        p = pd.read_parquet(f'{CACHE}/{f}.parquet')
        p = p[p.error.isna()] if 'error' in p.columns else p
        A = p.pivot_table(index='uid', columns='arm', values='gap')
        r = {}
        for arm in A.columns:
            if arm == 'clean':
                continue
            sh = (A[arm] - A['clean']).dropna()
            m, lo, hi = boot(sh.to_numpy())
            r[arm] = dict(n=int(len(sh)), mean=m, lo=lo, hi=hi)
        OUT['matched'][tag] = dict(
            file=f,
            mtime=time.strftime(
                '%Y-%m-%d %H:%M', time.gmtime(os.path.getmtime(f'{CACHE}/{f}.parquet'))
            ),
            arms=r,
            clean_mean=float(A['clean'].mean()),
        )
        L.append(
            f'--- {f}: clean mean {A["clean"].mean():+.3f}; '
            + '; '.join(
                f"{a} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] (n {v['n']})"
                for a, v in r.items()
            )
        )
    except Exception as ex:
        L.append(f'--- {f}: not available ({type(ex).__name__}: {str(ex)[:120]})')
json.dump(OUT, open(f'{XA}/figdata_objrest_llava.json', 'w'))
open(f'{XA}/report_FD4_objrest.txt', 'w').write('\n'.join(L))
print('\n'.join(L)[:6000], flush=True)
