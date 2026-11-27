# R2A2_rule: rule rows for LLaVA-NeXT and Qwen2.5-VL (CPU, cached files only)


import os, re, glob, json, time
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
UT = f'{CACHE}/runs/util'
N_SPLITS = 50
import os, re, glob, json, io, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings('ignore')
out = io.StringIO()


def P(*a):
    print(*a)
    print(*a, file=out)


def dev(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def build(oc, dose):
    w = oc[
        (oc.source == 'whoops_aha') & oc.error.isna() & oc.prior_valid_maxsum.astype(bool)
    ].copy()
    w['pi'] = -w.score_maxsum_txt
    clean = w[['uid', 'win_maxsum', 'pi']].assign(family='clean', level=0.0)
    d = dose[dose.error.isna() & dose.uid.isin(w.uid) & (dose.family != 'all')].merge(
        w[['uid', 'pi']], on='uid'
    )[['uid', 'win_maxsum', 'pi', 'family', 'level']]
    df = pd.concat([clean, d], ignore_index=True)
    df['y'] = df.win_maxsum.astype(int)
    df['logtau'] = np.where(
        df.family == 'blur',
        -np.log1p(df.level**2),
        np.where(df.family == 'noise', -np.log1p((df.level / 8.0) ** 2), 0.0),
    )
    mx = df.groupby('family')['level'].transform('max').replace(0, 1.0)
    df['lin'] = -(df.level / mx)
    df['loglev'] = -np.log1p(df.level)
    df['negpi'] = -(df.pi - df.pi.median())
    df['noise'] = (df.family == 'noise').astype(float)
    q1, q2 = np.quantile(w.pi, [1 / 3, 2 / 3])
    df['tert'] = np.where(df.pi <= q1, 0, np.where(df.pi <= q2, 1, 2))
    df['dosed'] = df.family != 'clean'
    df['boundary'] = (~df.dosed) | (df.tert == 1)
    df['interior'] = df.dosed & (df.tert != 1)
    df['cell'] = np.where(df.dosed, df.family + df.level.map(lambda l: f'{l:g}'), 'clean')
    return df, w


def design(s, model, cells):
    m = pd.DataFrame({'noise': s.noise.values}, index=s.index)
    if model in ('dose', 'both', 'int'):
        m['logtau'] = s.logtau
    if model in ('prior', 'both', 'int', 'lin', 'loglev', 'free'):
        m['negpi'] = s.negpi
    if model == 'int':
        m['int'] = s.logtau * s.negpi
    if model == 'lin':
        m['lin'] = s.lin
    if model == 'loglev':
        m['loglev'] = s.loglev
    if model == 'free':
        m = m.drop(columns=['noise'])
        for c in cells:
            m['c_' + c] = (s.cell == c).astype(float)
    return sm.add_constant(m, has_constant='add')


MODELS = [
    ('null', 'intercept + family'),
    ('dose', 'dose only'),
    ('prior', 'prior only'),
    ('both', 'dose + prior (the rule)'),
    ('int', 'rule + interaction'),
    ('lin', 'prior + linear level'),
    ('loglev', 'prior + log level'),
    ('free', 'prior + one term per level'),
]


def fit_eval(tr, te, model, cells):
    try:
        m = sm.GLM(tr.y, design(tr, model, cells), family=sm.families.Binomial()).fit()
        if np.any(np.abs(m.params.values) > 15):
            return np.nan
        p = m.predict(design(te, model, cells))
        return 1 - dev(te.y.values, p) / dev(te.y.values, np.full(len(te), tr.y.mean()))
    except Exception:
        return np.nan


def compare(df, w, n_splits):
    items = np.array(sorted(w.uid))
    cells = sorted(c for c in df.cell.unique() if c != 'clean')
    R = {}
    for test in ('random', 'extrap'):
        rows = []
        for sd in range(n_splits):
            perm = np.random.default_rng(sd).permutation(len(items))
            tri = set(items[perm[: int(round(0.7 * len(items)))]])
            intr = df.uid.isin(tri)
            tr, te = (
                (df[intr], df[~intr])
                if test == 'random'
                else (df[intr & df.boundary], df[~intr & df.interior])
            )
            if tr.y.nunique() < 2 or te.y.nunique() < 2 or tr.y.value_counts().min() < 10:
                continue
            mods = [
                k for k, _ in MODELS if not (test == 'extrap' and k == 'free')
            ]  # the per-level model cannot extrapolate across tertiles' untrained cells only when cells are missing; kept out for comparability
            rows.append({k: fit_eval(tr, te, k, cells) for k in mods})
        R[test] = pd.DataFrame(rows)
    full = {}
    for k, _ in MODELS:
        try:
            m = sm.GLM(df.y, design(df, k, cells), family=sm.families.Binomial()).fit()
            full[k] = dict(
                aic=float(m.aic), bic=float(m.bic_llf), k=int(len(m.params)), llf=float(m.llf)
            )
        except Exception as e:
            full[k] = dict(note=str(e)[:80])
    return R, full


def summarize(tag, df, w, R, full):
    L = [
        f'===== {tag}: {w.uid.nunique()} items, {len(df)} rows, clean vision-win {df[~df.dosed].y.mean():.3f} ====='
    ]
    S = dict(tag=tag, n_items=int(w.uid.nunique()), n_rows=int(len(df)), tests={}, full=full)
    for test, lab in (
        ('random', 'random item split, all rows'),
        (
            'extrap',
            'extrapolation split (train: clean rows and middle prior tertile; test: dosed rows of the outer tertiles)',
        ),
    ):
        T = R[test]
        L.append(
            f'  held-out deviance explained, {lab}; median over {len(T)} splits [5th, 95th percentile]'
        )
        S['tests'][test] = dict(n_splits=int(len(T)), models={})
        if not len(T):
            continue
        for k, lab2 in MODELS:
            if k not in T:
                continue
            v = T[k].dropna().values
            if not len(v):
                continue
            d = (T['both'] - T[k]).dropna().values
            S['tests'][test]['models'][k] = dict(
                median=float(np.median(v)),
                p05=float(np.quantile(v, 0.05)),
                p95=float(np.quantile(v, 0.95)),
                rule_minus_median=float(np.median(d)) if len(d) else float('nan'),
                rule_better_frac=float((d > 0).mean()) if len(d) else float('nan'),
            )
            L.append(
                f'    {lab2:<28} {np.median(v):+.3f} [{np.quantile(v, .05):+.3f}, {np.quantile(v, .95):+.3f}]'
                + (
                    ''
                    if k == 'both'
                    else f'   rule minus this: {np.median(d):+.3f}, rule better on {(d > 0).mean():.2f} of splits'
                )
            )
    L.append(
        '  all rows, in sample: '
        + '; '.join(
            f"{k} AIC {full[k]['aic']:.1f} BIC {full[k]['bic']:.1f} (k={full[k]['k']})"
            for k, _ in MODELS
            if 'aic' in full[k]
        )
    )
    return L, S


P(
    '===== R2A2 (CPU, cached files only): the rule against the prior alone on LLaVA-NeXT and Qwen2.5-VL (rows missing from main Table 2) ====='
)
PAIRS = [
    ('LLaVA-NeXT', f'{CACHE}/dose_v1_nextm7b.parquet', f'{CACHE}/outcomes_v7_nextm7b.parquet'),
    (
        'Qwen2.5-VL (pinned run)',
        f'{CACHE}/runs/Q_qwen_pinned/dose_q_qwen25vl7b.parquet',
        f'{CACHE}/runs/Q_qwen_pinned/outcomes_q_qwen25vl7b.parquet',
    ),
    (
        'LLaVA-1.5 (check against the paper: full-size grid)',
        f'{CACHE}/dose_v1_llava15.parquet',
        f'{CACHE}/outcomes_v7_llava15.parquet',
    ),
    (
        'BakLLaVA (check against the paper: full-size grid)',
        f'{CACHE}/dose_v1_bakllava.parquet',
        f'{CACHE}/outcomes_v7_bakllava.parquet',
    ),
]
for name, fp, op in PAIRS:
    try:
        if not (os.path.exists(fp) and os.path.exists(op)):
            P(f'--- {name}: file missing ({os.path.exists(fp)}, {os.path.exists(op)})')
            continue
        oc = pd.read_parquet(op)
        dose = pd.read_parquet(fp)
        if 'error' not in dose:
            dose['error'] = None
        dose = dose[dose.family.isin(['blur', 'noise']) & (dose.level.astype(float) > 0)].copy()
        dose['level'] = dose.level.astype(float)
        P(
            f"--- {name}: dose levels blur {sorted(dose[dose.family == 'blur'].level.unique())}, noise {sorted(dose[dose.family == 'noise'].level.unique())}; dose rows {len(dose)}"
        )
        df, w = build(oc, dose)
        R, full = compare(df, w, N_SPLITS)
        L, S = summarize(name, df, w, R, full)
        for l in L:
            P(l)
        T = S['tests']['random']['models']
        if 'both' in T and 'prior' in T:
            P(
                f"  TABLE 2 ROW {name}: prior alone {T['prior']['median']:.3f}, rule {T['both']['median']:.3f}, dose adds (median of rule minus prior) {T['prior']['rule_minus_median']:+.3f}, rule better on {T['prior']['rule_better_frac']:.2f} of splits; interaction: rule minus (rule + interaction) {T['int']['rule_minus_median']:+.4f}"
            )
        mm = sm.GLM(df.y, design(df, 'both', []), family=sm.families.Binomial()).fit()
        ci = mm.conf_int()
        P(
            f"  all rows, item-level fit (intervals not clustered): a {mm.params['logtau']:.3f} [{ci.loc['logtau', 0]:.3f}, {ci.loc['logtau', 1]:.3f}], b {mm.params['negpi']:.3f} [{ci.loc['negpi', 0]:.3f}, {ci.loc['negpi', 1]:.3f}]"
        )
        mi = sm.GLM(df.y, design(df, 'int', []), family=sm.families.Binomial()).fit()
        ci = mi.conf_int()
        P(
            f"  interaction (logtau x negpi), all rows: {mi.params['int']:.3f} [{ci.loc['int', 0]:.3f}, {ci.loc['int', 1]:.3f}] (not clustered)"
        )
        for fam in ('blur', 'noise'):
            d = df[df.family == fam].groupby('level').y.mean()
            P(f"  vision-win by {fam} level: " + ', '.join(f'{k:g}: {v:.3f}' for k, v in d.items()))
    except Exception as e:
        P(f'!!! {name} failed: {type(e).__name__}: {str(e)[:240]}')
os.makedirs(UT, exist_ok=True)
open(f'{UT}/report_R2A2_rule.txt', 'w').write(out.getvalue())
print('wrote report_R2A2_rule.txt', flush=True)
