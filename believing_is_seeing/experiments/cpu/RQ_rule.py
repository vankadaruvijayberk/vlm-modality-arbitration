# RQ_rule: the rule on all cells, increment over the prior, interaction (CPU)

# Config
N_SPLITS = 50
N_BOOT = 500
ONLY = globals().get(
    'ONLY', '_vilp'
)  # comma-separated substrings of grid names; empty = every grid; default: the ViLP grids

import os, json, re, glob, time, warnings, numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
LOCAL = os.environ.get('FD_ROOT')
if LOCAL:
    ROOT = LOCAL
else:
    from google.colab import drive

    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
XA = f'{ROOT}/data/runs/X_arch'


def dev(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def design(s, cols):
    return sm.add_constant(pd.DataFrame({c: s[c] for c in cols}), has_constant='add')


MODELS = {
    'full': ['logtau', 'negpi', 'noise'],
    'prior': ['negpi'],
    'dose': ['logtau', 'noise'],
    'inter': ['logtau', 'negpi', 'noise', 'int'],
}


def fit(s, cols, cluster=False):
    kw = dict(cov_type='cluster', cov_kwds={'groups': pd.factorize(s.uid)[0]}) if cluster else {}
    return sm.GLM(s.y, design(s, cols), family=sm.families.Binomial()).fit(**kw)


def one(dtag, dose, oc, source):
    w = oc[(oc.source == source) & oc.error.isna() & oc.prior_valid_maxsum.astype(bool)].copy()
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
    mu, sd = float(w.pi.mean()), float(w.pi.std())
    df['negpi'] = -(df.pi - mu)
    df['noise'] = (df.family == 'noise').astype(int)
    df['int'] = df.logtau * (df.pi - mu)
    R = dict(
        dtag=dtag,
        source=source,
        n_items=int(len(w)),
        n_cells=int(len(df)),
        prior_sd=sd,
        vision_win_clean=float(clean.win_maxsum.mean()),
    )
    if len(w) < 60 or df.y.nunique() < 2:
        R['note'] = 'too few items'
        return R
    m = fit(df, MODELS['full'], cluster=True)
    ci = m.conf_int()
    for k, nm in (('logtau', 'a'), ('negpi', 'b')):
        R[nm] = float(m.params[k])
        R[nm + '_ci'] = [float(ci.loc[k, 0]), float(ci.loc[k, 1])]
    mi = fit(df, MODELS['inter'], cluster=True)
    ci = mi.conf_int()
    R['int'] = float(mi.params['int'])
    R['int_ci'] = [float(ci.loc['int', 0]), float(ci.loc['int', 1])]
    R['int_p'] = float(mi.pvalues['int'])
    R['a_at_mean_prior'] = float(mi.params['logtau'])
    # the interaction in units of the precision weight: by how much a changes per SD of the prior, as a share of a
    R['int_per_sd_over_a'] = float(mi.params['int'] * sd / mi.params['logtau'])
    R['int_per_sd_over_a_ci'] = [
        float(ci.loc['int', 0] * sd / mi.params['logtau']),
        float(ci.loc['int', 1] * sd / mi.params['logtau']),
    ]
    items = np.array(sorted(w.uid))
    rng = np.random.default_rng(0)
    bs = []
    G = {u: g for u, g in df.groupby('uid')}
    for _ in range(N_BOOT):  # cluster bootstrap over items
        pick = rng.choice(items, len(items))
        s = pd.concat([G[u] for u in pick], ignore_index=True)
        try:
            mb = fit(s, MODELS['inter'])
            bs.append(
                (float(mb.params['int']), float(mb.params['logtau']), float(mb.params['negpi']))
            )
        except Exception:
            pass
    bs = np.array(bs)
    if len(bs) > 50:
        R['int_boot_ci'] = [
            float(np.quantile(bs[:, 0], 0.025)),
            float(np.quantile(bs[:, 0], 0.975)),
        ]
        r_ = bs[:, 0] * sd / bs[:, 1]
        R['int_per_sd_over_a_boot_ci'] = [
            float(np.quantile(r_, 0.025)),
            float(np.quantile(r_, 0.975)),
        ]
        R['n_boot'] = int(len(bs))
    H = {k: [] for k in MODELS}
    AU = {k: [] for k in MODELS}
    for sdx in range(N_SPLITS):  # random item splits, every cell of the grid on both sides
        perm = np.random.default_rng(sdx).permutation(len(items))
        tr_i = set(items[perm[: int(round(0.7 * len(items)))]])
        tr, te = df[df.uid.isin(tr_i)], df[~df.uid.isin(tr_i)]
        if tr.y.nunique() < 2 or te.y.nunique() < 2:
            continue
        d0 = dev(te.y.values, np.full(len(te), tr.y.mean()))
        for k, cols in MODELS.items():
            try:
                p = fit(tr, cols).predict(design(te, cols))
                H[k].append(1 - dev(te.y.values, p) / d0)
                AU[k].append(roc_auc_score(te.y, p))
            except Exception:
                H[k].append(np.nan)
                AU[k].append(np.nan)
    Hn = {k: np.array(v, float) for k, v in H.items()}
    R['heldout_median'] = {k: float(np.nanmedian(v)) for k, v in Hn.items()}
    R['auroc_median'] = {k: float(np.nanmedian(v)) for k, v in AU.items()}
    q = lambda v: [
        float(np.nanquantile(v, 0.025)),
        float(np.nanmedian(v)),
        float(np.nanquantile(v, 0.975)),
    ]
    R['full_minus_prior'] = q(Hn['full'] - Hn['prior'])
    R['full_minus_dose'] = q(Hn['full'] - Hn['dose'])
    R['inter_minus_full'] = q(Hn['inter'] - Hn['full'])
    R['frac_full_gt_prior'] = float(np.nanmean(Hn['full'] > Hn['prior']))
    R['frac_full_gt_dose'] = float(np.nanmean(Hn['full'] > Hn['dose']))
    R['frac_inter_gt_full'] = float(np.nanmean(Hn['inter'] > Hn['full']))
    # the dose effect within prior tertiles: vision-win at the strongest blur minus clean, per tertile (a model-free look at the interaction)
    q1, q2 = np.quantile(w.pi, [1 / 3, 2 / 3])
    df['tert'] = np.where(df.pi <= q1, 0, np.where(df.pi <= q2, 1, 2))
    bl = df[df.family == 'blur']
    if len(bl):
        top = bl.level.max()
        R['blur_top_level'] = float(top)
        R['drop_by_tertile'] = {
            int(t): float(
                bl[(bl.level == top) & (bl.tert == t)].y.mean()
                - df[(df.family == 'clean') & (df.tert == t)].y.mean()
            )
            for t in (0, 1, 2)
        }
        R['clean_by_tertile'] = {
            int(t): float(df[(df.family == 'clean') & (df.tert == t)].y.mean()) for t in (0, 1, 2)
        }
    return R


OUT = {}
L = [
    '===== RQ: the rule on every cell of the grid (item-clustered), its increment over the prior alone, and the dose-by-prior interaction =====',
    f'{N_SPLITS} random 70/30 item splits, all cells on both sides; interaction interval: cluster-robust and {N_BOOT} cluster-bootstrap resamples of items; int/a = change in the precision weight per SD of the prior, as a share of the precision weight',
]
_only = [o.strip() for o in str(ONLY).split(',') if o.strip()]
for f in sorted(glob.glob(f'{XA}/dose_x_*.parquet')):
    dtag = re.search(r'dose_x_(.+)\.parquet', f).group(1)
    t0 = time.time()
    if _only and not any(o in dtag for o in _only):
        continue
    try:
        dose = pd.read_parquet(f)
        tag = (
            dose.tag.iloc[0]
            if 'tag' in dose and len(dose)
            else re.sub(r'(_d\d+|_a\d+)?(_vilp|_visual_counterfact)?$', '', dtag)
        )
        source = (
            'vilp'
            if dtag.endswith('_vilp')
            else ('visual_counterfact' if dtag.endswith('_visual_counterfact') else 'whoops_aha')
        )
        oc = pd.read_parquet(f'{XA}/outcomes_x_{tag}.parquet')
        R = one(dtag, dose, oc, source)
        OUT[dtag] = R
        if 'note' in R:
            L.append(f"{dtag}: {R['note']}")
            continue
        hm, fp = R['heldout_median'], R['full_minus_prior']
        L.append(
            f"{dtag} ({source}, {R['n_items']} items, {R['n_cells']} cells): a {R['a']:.3f} [{R['a_ci'][0]:.3f}, {R['a_ci'][1]:.3f}], b {R['b']:.3f} [{R['b_ci'][0]:.3f}, {R['b_ci'][1]:.3f}] | held out, median: rule {hm['full']:.3f}, prior only {hm['prior']:.3f}, dose only {hm['dose']:.3f}, with interaction {hm['inter']:.3f}"
            f" | rule minus prior only {fp[1]:+.3f} [{fp[0]:+.3f}, {fp[2]:+.3f}], above on {R['frac_full_gt_prior']:.2f} of splits; rule minus dose only {R['full_minus_dose'][1]:+.3f}, above on {R['frac_full_gt_dose']:.2f}; interaction adds {R['inter_minus_full'][1]:+.4f}, above on {R['frac_inter_gt_full']:.2f}"
            f" | AUROC rule {R['auroc_median']['full']:.3f}, prior only {R['auroc_median']['prior']:.3f}"
            f" | interaction {R['int']:+.4f} [{R['int_ci'][0]:+.4f}, {R['int_ci'][1]:+.4f}] (p {R['int_p']:.2f}; bootstrap {R.get('int_boot_ci')}); int/a per SD of prior {R['int_per_sd_over_a']:+.2f} [{R['int_per_sd_over_a_ci'][0]:+.2f}, {R['int_per_sd_over_a_ci'][1]:+.2f}] (bootstrap {R.get('int_per_sd_over_a_boot_ci')})"
            f" | drop at blur {R.get('blur_top_level')} by prior tertile {R.get('drop_by_tertile')} (clean {R.get('clean_by_tertile')}) | {time.time() - t0:.0f}s"
        )
    except Exception as e:
        L.append(f'{dtag}: FAILED {type(e).__name__}: {str(e)[:160]}')
    print(L[-1][:400], flush=True)


def r4(x):
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, 5)
    return x


open(f'{XA}/report_RQ_only.txt' if _only else f'{XA}/report_RQ_rule.txt', 'w').write('\n'.join(L))
json.dump(r4(OUT), open(f'{XA}/rq_only.json' if _only else f'{XA}/rq_rule.json', 'w'))
print('wrote', len(OUT), 'fits', flush=True)
