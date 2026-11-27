"""Additive fit for Qwen2.5-VL on its run under one pinned library version (Supp. H protocol).
Run from results/per_item, which holds the two tables it reads.
logit P(vision win) = a log tau - b pi_c + c + noise_family; pi = -text-only margin, centred at 4.74.
Boundary cells (clean rows in every prior tertile, every dose in the middle tertile) of 70% of items fit;
interior cells (dosed rows in the outer tertiles) of the held-out 30% score. Cluster = image (uid).
"""

import sys, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

CENTER = 4.74
out = pd.read_parquet('outcomes_q_qwen25vl7b.parquet')
dose = pd.read_parquet('dose_q_qwen25vl7b.parquet')
w = out[(out.source == 'whoops_aha') & out.prior_valid_maxsum & out.error.isna()].copy()
w['pi'] = -w.score_maxsum_txt
clean = w[['uid', 'win_maxsum', 'pi']].assign(family='clean', level=0.0)
d = dose[dose.error.isna() & dose.uid.isin(w.uid)].merge(w[['uid', 'pi']], on='uid')
d = d[['uid', 'win_maxsum', 'pi', 'family', 'level']]
df = pd.concat([clean, d], ignore_index=True)
df['y'] = df.win_maxsum.astype(int)
df['logtau'] = np.where(
    df.family == 'blur',
    -np.log1p(df.level**2),
    np.where(df.family == 'noise', -np.log1p((df.level / 8.0) ** 2), 0.0),
)
df['pic'] = df.pi - CENTER
df['noise'] = (df.family == 'noise').astype(int)
q1, q2 = np.quantile(w.pi, [1 / 3, 2 / 3])
df['tert'] = np.where(df.pi <= q1, 0, np.where(df.pi <= q2, 1, 2))
df['dosed'] = df.family != 'clean'
df['boundary'] = (~df.dosed) | (df.tert == 1)
df['interior'] = df.dosed & (df.tert != 1)

items = np.array(sorted(w.uid))
rng = np.random.default_rng(42)
perm = rng.permutation(len(items))
train_items = set(items[perm[: int(round(0.7 * len(items)))]])
df['train'] = df.uid.isin(train_items)
print(
    f"items {len(w)}, rows {len(df)}, prior tertile edges {q1:.2f} {q2:.2f}, median prior {np.median(w.pi):.2f}"
)
print('vision-win by tertile (clean):', df[~df.dosed].groupby('tert').y.mean().round(3).to_dict())


def X(sub, inter=False):
    m = pd.DataFrame({'logtau': sub.logtau, 'negpi': -sub.pic, 'noise': sub.noise})
    if inter:
        m['int'] = sub.logtau * sub.pic
    return sm.add_constant(m, has_constant='add')


def fit(sub, inter=False):
    g = pd.factorize(sub.uid)[0]
    return sm.GLM(sub.y, X(sub, inter), family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': g}
    )


def dev(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


def heldout(tr, te, inter=False, yperm=None):
    trf = tr.copy()
    if yperm is not None:
        trf['y'] = yperm
    m = fit(trf, inter)
    p = m.predict(X(te, inter))
    p0 = np.full(len(te), trf.y.mean())
    return 1 - dev(te.y.values, p) / dev(te.y.values, p0), m, p


tr = df[df.train & df.boundary]
te = df[~df.train & df.interior]
de, m, p = heldout(tr, te)
ci = m.conf_int()
print('\nF1 (boundary train -> interior test)')
for k, nm in [('logtau', 'a'), ('negpi', 'b'), ('const', 'c'), ('noise', 'noise')]:
    print(
        f"  {nm} = {m.params[k]:.3f} [{ci.loc[k,0]:.3f}, {ci.loc[k,1]:.3f}]  p={m.pvalues[k]:.3g}"
    )
print(
    f"  n = {len(tr)}/{tr.uid.nunique()}; test rows {len(te)}/{te.uid.nunique()}; min interior cell items "
    f"{te.groupby(['family','level','tert']).uid.nunique().min()}"
)
print(f"  held-out deviance explained {de:.3f}; AUROC {roc_auc_score(te.y, p):.3f}")
rng2 = np.random.default_rng(0)
null = [heldout(tr, te, yperm=rng2.permutation(tr.y.values))[0] for _ in range(200)]
print(f"  permutation null mean {np.mean(null):.4f}, p95 {np.quantile(null, .95):.4f}")
de4, m4, _ = heldout(tr, te, inter=True)
print(
    f"  dF4 (add logtau x prior): {de4 - de:+.3f}; interaction {m4.params['int']:.3f} p={m4.pvalues['int']:.3g}"
)
# in-distribution: item-disjoint split over all cells
tr_all = df[df.train]
te_all = df[~df.train]
de_in, _, p_in = heldout(tr_all, te_all)
print(
    f"  in-distribution deviance explained {de_in:.3f}, AUROC {roc_auc_score(te_all.y, p_in):.3f}"
)
# all items, all cells (descriptive)
mall = fit(df)
cia = mall.conf_int()
print(
    f"\nAll cells, all items: a {mall.params['logtau']:.3f} [{cia.loc['logtau',0]:.3f}, {cia.loc['logtau',1]:.3f}], "
    f"b {mall.params['negpi']:.3f} [{cia.loc['negpi',0]:.3f}, {cia.loc['negpi',1]:.3f}]"
)
# precision-proxy check: level dummies with prior slope, Spearman with log tau
for fam in ['blur', 'noise']:
    s = df[(df.family == fam) | (~df.dosed)].copy()
    lv = pd.get_dummies(s.level.astype(str), prefix='L', drop_first=True).astype(float)
    Xl = sm.add_constant(pd.concat([lv, -s.pic.rename('negpi')], axis=1))
    ml = sm.GLM(s.y, Xl, family=sm.families.Binomial()).fit()
    eff = [0.0] + [ml.params[c] for c in lv.columns]
    levels = [0.0] + [float(c[2:]) for c in lv.columns]
    lt = [0.0] + [
        (-np.log1p(l**2) if fam == 'blur' else -np.log1p((l / 8) ** 2)) for l in levels[1:]
    ]
    print(
        f"  proxy check {fam}: level effects {np.round(eff,3).tolist()}  Spearman with log tau {spearmanr(eff, lt).correlation:.2f}"
    )
# bootstrap a, b over training images
B = 2000
rb = np.random.default_rng(1)
trI = tr.uid.unique()
ab = []
grp = {u: g for u, g in tr.groupby('uid')}
for _ in range(B):
    s = pd.concat([grp[u] for u in rb.choice(trI, len(trI))], ignore_index=True)
    try:
        mm = sm.GLM(s.y, X(s), family=sm.families.Binomial()).fit()
        ab.append((mm.params['logtau'], mm.params['negpi']))
    except Exception:
        pass
ab = np.array(ab)
print(
    f"  bootstrap ({len(ab)}): a [{np.quantile(ab[:,0],.025):.3f}, {np.quantile(ab[:,0],.975):.3f}], b [{np.quantile(ab[:,1],.025):.3f}, {np.quantile(ab[:,1],.975):.3f}]"
)
