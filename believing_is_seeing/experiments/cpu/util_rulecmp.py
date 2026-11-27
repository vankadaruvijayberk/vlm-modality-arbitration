# util_rulecmp: the additive rule against alternative rules on every dose grid (CPU, saved files only)

TAGS = globals().get(
    'TAGS', []
)  # dose tags to include (e.g. 'llava15_x_d336'); empty = every dose file found
DIRS = globals().get(
    'DIRS',
    [
        ['vlm-geometry-arbitration/data/runs/X_arch', 'x'],
        ['vlm-geometry-arbitration/data/runs/S_stage_sweep', 's'],
    ],
)
N_SPLITS = int(globals().get('N_SPLITS', 50))
OUT_NAME = globals().get('OUT_NAME', 'rulecmp')
OUT_DIR = globals().get('OUT_DIR', 'vlm-geometry-arbitration/data/runs/util')
ROOT = globals().get('ROOT', '/content/drive/MyDrive')

# free utility (no model, no API): the two-term rule against one-term and alternative-dose models, from saved outcome and dose files
# Per model: binomial GLMs of the outcome (image answer wins) on item-held-out splits. Rows: the clean image and every blur/noise level
# of every prior-valid WHOOPS item. Terms: logtau (the paper's precision proxy), negpi (minus the text-only margin), a noise-family dummy.
# Models: null (intercept + family), dose only, prior only, both (the rule), both + interaction, and three alternative dose codings with
# the prior (level linear, log level, one free coefficient per level). Two tests: (1) random 70/30 item split, all rows;
# (2) the paper's extrapolation split (train on clean rows and the middle prior tertile, test on dosed rows of the outer tertiles).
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
    w['m_img'] = w['score_maxsum_img'] if 'score_maxsum_img' in w else np.nan
    clean = w[['uid', 'win_maxsum', 'pi', 'm_img']].assign(family='clean', level=0.0)
    dd = dose[dose.error.isna() & dose.uid.isin(w.uid) & (dose.family != 'all')].copy()
    dd['m_img'] = dd['score_maxsum_img'] if 'score_maxsum_img' in dd else np.nan
    d = dd.merge(w[['uid', 'pi']], on='uid')[
        ['uid', 'win_maxsum', 'pi', 'family', 'level', 'm_img']
    ]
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


def continuous(df):
    """The image-run score (image answer minus expected answer, nats) regressed on the text-only score and the dose.
    Null to compare with: image score = text score + a shift that does not depend on the prior (slope 1 on the text score).
    """
    d = df[np.isfinite(df.m_img)].copy()
    if len(d) < 200:
        return dict(note=f'{len(d)} rows with a continuous image score')
    d['m_txt'] = -d.pi
    g = pd.factorize(d.uid)[0]
    X = sm.add_constant(pd.DataFrame({'m_txt': d.m_txt, 'logtau': d.logtau, 'noise': d.noise}))
    m = sm.OLS(d.m_img, X).fit(cov_type='cluster', cov_kwds={'groups': g})
    ci = m.conf_int()
    Xi = X.assign(int=d.m_txt * d.logtau)
    mi = sm.OLS(d.m_img, Xi).fit(cov_type='cluster', cov_kwds={'groups': g})
    r2 = lambda cols: float(sm.OLS(d.m_img, sm.add_constant(d[cols])).fit().rsquared)
    c = d[~d.dosed]
    shift = c.m_img - c.m_txt
    out = dict(
        n_rows=int(len(d)),
        n_items=int(d.uid.nunique()),
        slope_txt=float(m.params['m_txt']),
        slope_txt_ci=[float(ci.loc['m_txt', 0]), float(ci.loc['m_txt', 1])],
        slope_logtau=float(m.params['logtau']),
        slope_logtau_ci=[float(ci.loc['logtau', 0]), float(ci.loc['logtau', 1])],
        r2=float(m.rsquared),
        r2_txt_only=r2(['m_txt']),
        r2_dose_only=r2(['logtau', 'noise']),
        resid_sd=float(np.sqrt(m.scale)),
        interaction=float(mi.params['int']),
        interaction_p=float(mi.pvalues['int']),
        clean_shift_mean=float(shift.mean()),
        clean_shift_sd=float(shift.std()),
        clean_shift_vs_txt_r=(
            float(np.corrcoef(shift, c.m_txt)[0, 1]) if len(c) > 5 else float('nan')
        ),
    )
    out['b_implied'] = float(out['slope_txt'] / (out['resid_sd'] * np.sqrt(3) / np.pi))
    out['a_implied'] = float(out['slope_logtau'] / (out['resid_sd'] * np.sqrt(3) / np.pi))
    return out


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
    cr = continuous(df)
    S['continuous'] = cr
    if 'slope_txt' in cr:
        L.append(
            f"  continuous image score on text-only score and dose (OLS, clustered by item; {cr['n_rows']} rows): slope on the text score {cr['slope_txt']:.2f} [{cr['slope_txt_ci'][0]:.2f}, {cr['slope_txt_ci'][1]:.2f}] (1 = prior carried over unchanged, 0 = prior ignored); slope on log tau {cr['slope_logtau']:.2f} [{cr['slope_logtau_ci'][0]:.2f}, {cr['slope_logtau_ci'][1]:.2f}]; R2 {cr['r2']:.3f} (text only {cr['r2_txt_only']:.3f}, dose only {cr['r2_dose_only']:.3f}); residual SD {cr['resid_sd']:.2f}; text-by-dose interaction {cr['interaction']:+.3f} (p {cr['interaction_p']:.3f})"
        )
        L.append(
            f"    clean image: shift (image score minus text score) mean {cr['clean_shift_mean']:+.2f}, SD {cr['clean_shift_sd']:.2f}, correlation of the shift with the text score {cr['clean_shift_vs_txt_r']:+.2f} (0 = a shift independent of the prior); logistic weights implied by the linear fit: a {cr['a_implied']:.2f}, b {cr['b_implied']:.2f}"
        )
    else:
        L.append(f"  continuous image score: {cr.get('note')}")
    L.append(
        '  all rows, in sample: '
        + '; '.join(
            f"{k} AIC {full[k]['aic']:.1f} BIC {full[k]['bic']:.1f} (k={full[k]['k']})"
            for k, _ in MODELS
            if 'aic' in full[k]
        )
    )
    return L, S


allS = []
found = []
for rel, pre in DIRS:
    d = rel if rel.startswith('/') else os.path.join(ROOT, rel)
    for fp in sorted(glob.glob(os.path.join(d, f'dose_{pre}_*.parquet'))):
        dtag = os.path.basename(fp)[len(f'dose_{pre}_') : -len('.parquet')]
        tag = re.sub(r'_(d|a)\d+$', '', dtag)
        if TAGS and dtag not in TAGS:
            continue
        op = os.path.join(d, f'outcomes_{pre}_{tag}.parquet')
        if not os.path.exists(op):
            P(f'skip {dtag}: no outcomes file for tag {tag}')
            continue
        found.append(dtag)
        try:
            oc = pd.read_parquet(op)
            dose = pd.read_parquet(fp)
            if 'error' not in dose:
                dose['error'] = None
            df, w = build(oc, dose)
            if w.uid.nunique() < 60 or df.y.nunique() < 2:
                P(f'skip {dtag}: too few items ({w.uid.nunique()})')
                continue
            R, full = compare(df, w, N_SPLITS)
            L, S = summarize(f'{pre}:{dtag}', df, w, R, full)
            allS.append(S)
            for l in L:
                P(l)
        except Exception as e:
            P(f'!!! {dtag} failed: {type(e).__name__}: {str(e)[:200]}')
P(f'\ndose files processed: {len(allS)} of {len(found)} found')
od = OUT_DIR if OUT_DIR.startswith('/') else os.path.join(ROOT, OUT_DIR)
os.makedirs(od, exist_ok=True)
open(os.path.join(od, f'{OUT_NAME}.txt'), 'w').write(out.getvalue())
json.dump(allS, open(os.path.join(od, f'{OUT_NAME}.json'), 'w'), indent=1)
print('wrote', os.path.join(od, f'{OUT_NAME}.txt'))
print('\nRUNNER_STATUS: ' + ('done' if allS else 'failed no dose file could be processed'))
