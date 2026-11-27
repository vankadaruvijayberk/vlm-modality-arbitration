# R2A_cpu: rule rows for LLaVA-NeXT and Qwen2.5-VL, and what the object crop changes (CPU, cached files only)


import os, re, glob, json, time
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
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


P(
    '===== R2A (CPU, cached files only): (1) the rule on LLaVA-NeXT and Qwen2.5-VL for main Table 2; (2) what the object crop changes, per model ====='
)
# (1) find dose and outcome files for the two models
cands = []
for base, dirs, files in os.walk(ROOT):
    if base.count(os.sep) - ROOT.count(os.sep) > 4:
        dirs[:] = []
        continue
    for f in files:
        if (
            f.endswith('.parquet')
            and re.search(r'(dose|outcomes)', f)
            and re.search(r'(nextm7b|qwen)', f)
        ):
            cands.append(os.path.join(base, f))
P(f'candidate files: {len(cands)}')
info = {}
for fp in sorted(cands):
    try:
        d = pd.read_parquet(fp)
        info[fp] = d
        P(
            f"  {fp[len(ROOT)+1:]}: {len(d)} rows, {time.strftime('%Y-%m-%d', time.gmtime(os.path.getmtime(fp)))}; columns {list(d.columns)[:40]}"
        )
        for c in ('family', 'level', 'source'):
            if c in d.columns:
                P(f'      {c}: {sorted(map(str, d[c].dropna().unique()))[:30]}')
    except Exception as e:
        P(f'  {fp}: unreadable {type(e).__name__}: {str(e)[:80]}')


def norm_oc(oc):
    oc = oc.copy()
    for want, alts in (
        ('win_maxsum', ('win', 'image_wins', 'vision_win')),
        ('score_maxsum_txt', ('score_txt', 'txt_margin', 'prior_margin', 'score_maxsum_text')),
        ('prior_valid_maxsum', ('prior_valid',)),
    ):
        if want not in oc.columns:
            for a in alts:
                if a in oc.columns:
                    oc[want] = oc[a]
                    break
    if 'error' not in oc.columns:
        oc['error'] = None
    return oc


def norm_dose(d):
    d = d.copy()
    if 'win_maxsum' not in d.columns:
        for a in ('win', 'image_wins', 'vision_win'):
            if a in d.columns:
                d['win_maxsum'] = d[a]
                break
    if 'error' not in d.columns:
        d['error'] = None
    return d


done = []
doses = [f for f in info if 'dose' in os.path.basename(f)]
for fp in sorted(doses):
    b = os.path.basename(fp)
    m = re.match(r'dose_(.*?)_?((?:nextm7b|qwen)[a-z0-9]*?)(_(?:d|a)\d+)?\.parquet$', b)
    if not m:
        P(f'--- {b}: name not parsed')
        continue
    tag = m.group(2)
    ocs = [
        f
        for f in info
        if 'outcomes' in os.path.basename(f)
        and tag in os.path.basename(f)
        and os.path.dirname(f) == os.path.dirname(fp)
    ] or [f for f in info if 'outcomes' in os.path.basename(f) and tag in os.path.basename(f)]
    if not ocs:
        P(f'--- {b}: no outcomes file for {tag}')
        continue
    for op in sorted(ocs)[:3]:
        try:
            oc = norm_oc(info[op])
            dose = norm_dose(info[fp])
            need = [
                c
                for c in ('source', 'prior_valid_maxsum', 'score_maxsum_txt', 'uid', 'win_maxsum')
                if c not in oc.columns
            ] + [c for c in ('uid', 'family', 'level', 'win_maxsum') if c not in dose.columns]
            if need:
                P(f'--- {b} with {os.path.basename(op)}: missing columns {need}')
                continue
            df, w = build(oc, dose)
            if w.uid.nunique() < 60 or df.y.nunique() < 2:
                P(f'--- {b}: too few items ({w.uid.nunique()})')
                continue
            R, full = compare(df, w, N_SPLITS)
            L, S = summarize(f'{b} + {os.path.basename(op)}', df, w, R, full)
            for l in L:
                P(l)
            T = S['tests']['random']['models']
            if 'both' in T and 'prior' in T:
                P(
                    f"  TABLE 2 ROW: prior alone {T['prior']['median']:.3f}, rule {T['both']['median']:.3f}, dose adds (median of rule minus prior) {T['prior']['rule_minus_median']:+.3f}, rule better on {T['prior']['rule_better_frac']:.2f} of splits"
                )
            try:
                mm = sm.GLM(df.y, design(df, 'both', []), family=sm.families.Binomial()).fit()
                ci = mm.conf_int()
                P(
                    f"  all rows, item-level fit (not clustered): a {mm.params['logtau']:.3f} [{ci.loc['logtau', 0]:.3f}, {ci.loc['logtau', 1]:.3f}], b {mm.params['negpi']:.3f} [{ci.loc['negpi', 0]:.3f}, {ci.loc['negpi', 1]:.3f}]; cells {sorted(df.cell.unique())}"
                )
            except Exception as e:
                P(f'  full fit failed: {str(e)[:100]}')
            done.append(b)
        except Exception as e:
            P(f'!!! {b} with {os.path.basename(op)} failed: {type(e).__name__}: {str(e)[:200]}')
# (2) what the object crop changes (unit N per-item files)
P(
    '\n===== crop: decisions changed by the object crop and by the random crop, per model (win = outcome score > 0 where stored, else gap sign) ====='
)
rng = np.random.default_rng(0)
for fp in sorted(glob.glob(f'{XA}/enh_x_*.parquet')):
    try:
        nd = pd.read_parquet(fp)
        ok = nd[nd.error.isna()] if 'error' in nd else nd
        tag = os.path.basename(fp)[6:-8]
        has_s = 's_clean' in ok and ok.s_clean.notna().any()
        mc = (ok.s_clean if has_s else ok.g_clean).to_numpy(float)
        wc = mc > 0
        line = [
            f'--- {tag}: {len(ok)} items ({int(wc.sum())} image-wins, {int((~wc).sum())} prior-wins), margin = {"outcome score" if has_s else "gap"}; median |clean margin| {np.nanmedian(np.abs(mc)):.2f}'
        ]
        for arm in ('crop_object', 'crop_random'):
            col = ('s_' if has_s else 'g_') + arm
            if col not in ok:
                continue
            ma = ok[col].to_numpy(float)
            k = np.isfinite(ma) & np.isfinite(mc)
            wa = ma > 0
            resc = k & ~wc & wa
            lost = k & wc & ~wa
            npw = int((k & ~wc).sum())
            niw = int((k & wc).sum())

            def q(sel, v):
                return 'n/a' if not sel.any() else f'{np.median(np.abs(v[sel])):.2f}'

            near = lambda sel, t: 'n/a' if not sel.any() else f'{(np.abs(mc[sel]) < t).mean():.2f}'
            line.append(
                f"    {arm}: n {int(k.sum())}; prior-wins reversed {int(resc.sum())} of {npw} ({resc.sum() / max(1, npw):.3f}); image-wins lost {int(lost.sum())} of {niw} ({lost.sum() / max(1, niw):.3f}); net change in vision-win {(wa[k].mean() - wc[k].mean()) * 100:+.1f} points"
            )
            line.append(
                f"        clean |margin|, median: reversed prior-wins {q(resc, mc)}, all prior-wins {q(k & ~wc, mc)}; lost image-wins {q(lost, mc)}, all image-wins {q(k & wc, mc)}"
            )
            line.append(
                f"        share of changed decisions with clean |margin| under 0.5 / under 1.0: reversed {near(resc, 0.5)} / {near(resc, 1.0)}; lost {near(lost, 0.5)} / {near(lost, 1.0)}; share of all items under 0.5 / 1.0: {near(k, 0.5)} / {near(k, 1.0)}"
            )
            line.append(
                f"        margin after the crop, median: reversed prior-wins {q(resc, ma)}, lost image-wins {q(lost, ma)}; mean margin shift on prior-wins {np.nanmean((ma - mc)[k & ~wc]):+.2f}, on image-wins {np.nanmean((ma - mc)[k & wc]):+.2f}"
            )
        for l in line:
            P(l)
    except Exception as e:
        P(f'!!! {os.path.basename(fp)}: {type(e).__name__}: {str(e)[:160]}')
os.makedirs(UT, exist_ok=True)
open(f'{UT}/report_R2A_cpu.txt', 'w').write(out.getvalue())
print('wrote report_R2A_cpu.txt', flush=True)
