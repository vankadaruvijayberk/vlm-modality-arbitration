# R2B_api: sensitivity of the API-model fits to replies that match neither answer set (CPU, cached replies only)


import os, glob, json, io, warnings
import numpy as np, pandas as pd, statsmodels.api as sm

warnings.filterwarnings('ignore')
if os.environ.get('R2B_ROOT'):
    ROOT = os.environ['R2B_ROOT']
else:
    from google.colab import drive

    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
UT = f'{CACHE}/runs/util'
FR = f'{CACHE}/runs/FR_frontier'
out = io.StringIO()


def P(s=''):
    print(s, flush=True)
    out.write(s + '\n')


P(
    '===== R2B (CPU, cached API replies only, no new calls): how sensitive the API fits are to replies that match neither answer set ====='
)
pri = []
for t in ('nextm7b', 'llava15', 'bakllava', 'qwen25vl7b'):
    p = f'{CACHE}/outcomes_v7_{t}.parquet'
    if os.path.exists(p):
        o = pd.read_parquet(p)
        o = o[o.error.isna()] if 'error' in o else o
        pri.append(o.set_index('uid').score_maxsum_txt.rename(t))
PRIOR = -pd.concat(pri, axis=1).mean(
    axis=1
)  # prior strength: minus the text-only margin, mean over the open models (as in the paper)
P(f'open-model prior from {len(pri)} models, {int(PRIOR.notna().sum())} items')


def fit(rows, name):
    df = pd.DataFrame(rows)
    if len(df) < 100 or df.y.nunique() < 2:
        return f'  {name:<58} too few rows ({len(df)})'
    df['logtau'] = np.where(
        df.fam == 'blur',
        -np.log1p(df.lvl**2),
        np.where(df.fam == 'noise', -np.log1p((df.lvl / 8.0) ** 2), 0.0),
    )
    df['noise'] = (df.fam == 'noise').astype(int)
    df['prior'] = PRIOR.reindex(df.uid).values
    d = df[np.isfinite(df.prior)].copy()
    d['negpi'] = -(d.prior - d.prior.median())
    X = sm.add_constant(d[['logtau', 'negpi', 'noise']], has_constant='add')
    m = sm.GLM(d.y, X, family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(d.uid)[0]}
    )
    ci = m.conf_int()
    f = lambda k: f"{m.params[k]:+.3f} [{ci.loc[k, 0]:+.3f}, {ci.loc[k, 1]:+.3f}]"
    return f"  {name:<58} a {f('logtau')}  b {f('negpi')}  rows {len(d)}, items {d.uid.nunique()}, clean vision-win {d[d.fam == 'clean'].y.mean():.3f}"


def rows_of(C, D, pv, other):
    """other: 'drop' (the paper), 0 (a reply matching neither set counts for the prior) or 1 (counts for the image)."""
    R = []
    for unit, g in (('C', C), ('D', D)):
        g = g[g.uid.isin(pv)]
        for r in g.itertuples(index=False):
            if r.label in ('fact', 'cofa'):
                y = int(r.label == 'cofa')
            elif other == 'drop':
                continue
            else:
                y = int(other)
            if unit == 'C':
                R.append(dict(uid=r.uid, y=y, fam='clean', lvl=0.0))
            else:
                fam = 'blur' if str(r.variant).startswith('blur') else 'noise'
                R.append(dict(uid=r.uid, y=y, fam=fam, lvl=float(str(r.variant)[len(fam) :])))
    return R


files = sorted(glob.glob(f'{FR}/calls_fr_*.parquet'))
P(f'stores: {[os.path.basename(f) for f in files]}')
for fp in files:
    tag = os.path.basename(fp)[len('calls_fr_') : -len('.parquet')]
    try:
        s = pd.read_parquet(fp)
        s = s[s.error.isna()] if 'error' in s else s
        s = s.sort_values(['unit', 'uid', 'variant']).reset_index(drop=True)
        Pt = s[s.unit == 'P'].drop_duplicates('uid').set_index('uid')
        C = s[s.unit == 'C']
        D = s[s.unit == 'D']
        if not len(Pt) or not len(C) or not len(D):
            P(
                f'--- {tag}: no text-only, clean or dose rows ({len(Pt)}, {len(C)}, {len(D)}); skipped'
            )
            continue
        P(f'--- {tag}: {len(s)} calls; text-only labels {Pt.label.value_counts().to_dict()}')
        pv = set(Pt[Pt.label == 'fact'].index)  # the paper: text-only reply in the expected set
        pv2 = set(
            Pt[Pt.label != 'cofa'].index
        )  # wider: every item whose text-only reply is not the image's answer
        for nm, g in (('clean', C), ('dose', D)):
            for pn, pset in (('paper prior-valid set', pv), ('wider set', pv2)):
                k = g[g.uid.isin(pset)]
                n_o = int((~k.label.isin(['fact', 'cofa'])).sum())
                P(
                    f'  {nm} rows, {pn}: {len(k)} rows on {k.uid.nunique()} items, {n_o} match neither set ({n_o / max(1, len(k)):.1%})'
                )
        P(fit(rows_of(C, D, pv, 'drop'), 'paper: neither-replies dropped, prior-valid items'))
        P(fit(rows_of(C, D, pv, 0), 'neither-replies counted for the prior'))
        P(fit(rows_of(C, D, pv, 1), 'neither-replies counted for the image'))
        P(
            fit(
                rows_of(C, D, pv2, 'drop'),
                'wider item set (text-only reply not the image answer), dropped',
            )
        )
        P(fit(rows_of(C, D, pv2, 0), 'wider item set, neither-replies counted for the prior'))
        P(fit(rows_of(C, D, pv2, 1), 'wider item set, neither-replies counted for the image'))
        k = D[D.uid.isin(pv)].copy()
        k['neither'] = (~k.label.isin(['fact', 'cofa'])).astype(float)
        P(
            '  share of replies matching neither set by dose, prior-valid items: '
            + ', '.join(f'{v}: {x:.3f}' for v, x in k.groupby('variant').neither.mean().items())
            + f"; clean: {(~C[C.uid.isin(pv)].label.isin(['fact', 'cofa'])).mean():.3f}"
        )
    except Exception as e:
        P(f'!!! {tag} failed: {type(e).__name__}: {str(e)[:240]}')
os.makedirs(UT, exist_ok=True)
open(f'{UT}/report_R2B_api.txt', 'w').write(out.getvalue())
print('wrote report_R2B_api.txt', flush=True)
