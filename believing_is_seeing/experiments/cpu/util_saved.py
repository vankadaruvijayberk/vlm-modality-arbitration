# util_saved: three checks on files the common-protocol notebook saved (CPU)

TAGS = globals().get('TAGS', [])  # model tags to include; empty = every outcomes file found
X_DIR = globals().get('X_DIR', 'vlm-geometry-arbitration/data/runs/X_arch')
OUT_NAME = globals().get('OUT_NAME', 'saved_checks')
OUT_DIR = globals().get('OUT_DIR', 'vlm-geometry-arbitration/data/runs/util')
ROOT = globals().get('ROOT', '/content/drive/MyDrive')
N_BOOT = int(globals().get('N_BOOT', 1000))

# three checks on files the shared notebook already saved (no model, no API)
# A. Readout against text-only baselines: does the mid-depth lens margin of the image run predict the decision beyond the prior?
# B. Object edits as decisions: share of image-wins reversed by each edit, with intervals and paired object-minus-rest differences.
# C. Band map split by outcome: the image-site and answer-site curves for conflicts the image won and conflicts the prior won.
import os, json, glob, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings('ignore')
D = os.path.join(ROOT, X_DIR)
OUT = os.path.join(ROOT, OUT_DIR)
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def ci(v, q=(2.5, 97.5)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (
        [float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))]
        if len(v) > 10
        else [float('nan')] * 2
    )


def auc(y, x):
    y = np.asarray(y)
    x = np.asarray(x, float)
    k = np.isfinite(x)
    return float(roc_auc_score(y[k], x[k])) if k.sum() > 10 and len(set(y[k])) > 1 else float('nan')


def boot_auc(y, cols, n=N_BOOT):
    """Item bootstrap of the AUROC of each column and of every difference against the first column."""
    y = np.asarray(y)
    X = {k: np.asarray(v, float) for k, v in cols.items()}
    names = list(X)
    out = {k: [] for k in names}
    N = len(y)
    for _ in range(n):
        i = rng.integers(0, N, N)
        if len(set(y[i])) < 2:
            continue
        for k in names:
            out[k].append(auc(y[i], X[k][i]))
    res = {k: dict(auc=auc(y, X[k]), ci=ci(out[k])) for k in names}
    for k in names[1:]:
        res[k]['minus_first'] = dict(
            diff=res[k]['auc'] - res[names[0]]['auc'],
            ci=ci(np.array(out[k]) - np.array(out[names[0]])),
        )
    return res


def oof(y, X):
    y = np.asarray(y)
    X = np.asarray(X, float).reshape(len(y), -1)
    if min(np.bincount(y)) < 5:
        return np.full(len(y), np.nan)
    return cross_val_predict(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        X,
        y,
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
        method='predict_proba',
    )[:, 1]


def at(M, q):
    return M[:, int(round(q * M.shape[1])) - 1]


def check_readout(tag):
    oc = pd.read_parquet(f'{D}/outcomes_x_{tag}.parquet')
    R = {}
    ok = oc[
        oc.error.isna()
        & oc.lens_img.notna()
        & oc.lens_txt.notna()
        & oc.prior_valid_maxsum.astype(bool)
    ]
    for src, s in ok.groupby('source'):
        y = s.win_maxsum.astype(int).values
        if len(s) < 40 or min(np.bincount(y, minlength=2)) < 8:
            continue
        Mi = np.stack([np.asarray(v, float) for v in s.lens_img.values])
        Mt = np.stack([np.asarray(v, float) for v in s.lens_txt.values])
        prior = s.score_maxsum_txt.values.astype(
            float
        )  # the text-only margin toward the image's answer: less negative = weaker prior = image-win more likely
        cols = {
            'prior': prior,
            'text_lens_0.625': at(Mt, 0.625),
            'lens_0.5': at(Mi, 0.5),
            'lens_0.625': at(Mi, 0.625),
            'lens_0.75': at(Mi, 0.75),
            'lens_0.625_minus_text_lens': at(Mi, 0.625) - at(Mt, 0.625),
        }
        cols['cv_prior'] = oof(y, prior)
        cols['cv_prior_plus_lens_0.625'] = oof(y, np.c_[prior, at(Mi, 0.625)])
        cols['cv_prior_plus_text_lens'] = oof(y, np.c_[prior, at(Mt, 0.625)])
        b = boot_auc(y, cols)
        k = np.isfinite(cols['cv_prior']) & np.isfinite(cols['cv_prior_plus_lens_0.625'])
        inc = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) > 1 and k[i].all():
                inc.append(
                    auc(y[i], cols['cv_prior_plus_lens_0.625'][i]) - auc(y[i], cols['cv_prior'][i])
                )
        b['increment_over_prior'] = dict(
            diff=b['cv_prior_plus_lens_0.625']['auc'] - b['cv_prior']['auc'], ci=ci(inc)
        )
        R[src] = dict(n=int(len(s)), vision_win=float(y.mean()), n_layers=int(Mi.shape[1]), **b)
    return R


def check_objrest(path):
    d = pd.read_parquet(path)
    d = d[d.error.isna()] if 'error' in d else d
    R = dict(n=int(len(d)))
    if not len(d):
        return R
    iw = d[d.g_clean > 0]
    R['n_image_wins'] = int(len(iw))
    arms = [c[2:] for c in d.columns if c.startswith('g_') and c != 'g_clean']
    F = {
        a: np.where(
            np.isfinite(iw[f'g_{a}'].values.astype(float)),
            (iw[f'g_{a}'].values.astype(float) < 0).astype(float),
            np.nan,
        )
        for a in arms
    }

    def bm(v):
        v = v[np.isfinite(v)]
        return dict(
            rate=float(v.mean()) if len(v) else float('nan'),
            n=int(len(v)),
            ci=(
                ci([v[rng.integers(0, len(v), len(v))].mean() for _ in range(N_BOOT)])
                if len(v) > 10
                else [float('nan')] * 2
            ),
        )

    def bd(a, b):
        k = np.isfinite(F[a]) & np.isfinite(F[b])
        x, z = F[a][k], F[b][k]
        if k.sum() < 10:
            return dict(n=int(k.sum()))
        return dict(
            diff=float(x.mean() - z.mean()),
            n=int(k.sum()),
            ci=ci(
                [
                    (x[i].mean() - z[i].mean())
                    for i in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))
                ]
            ),
        )

    R['reversed'] = {a: bm(F[a]) for a in arms}
    R['paired'] = {
        f'{f}_object_minus_rest': bd(f'{f}_object', f'{f}_rest')
        for f in ('gray', 'blur', 'noise')
        if f'{f}_object' in F and f'{f}_rest' in F
    }
    if 'gray_random' in F:
        R['paired']['gray_object_minus_elsewhere'] = bd('gray_object', 'gray_random')
    return R


def crossing(e, im, an):
    d = np.asarray(im) - np.asarray(an)
    for j in range(len(d) - 1):
        if d[j] > 0 >= d[j + 1]:
            return float(e[j] + (e[j + 1] - e[j]) * d[j] / (d[j] - d[j + 1]))
    return float('nan')


def check_band(path):
    b = pd.read_parquet(path)
    b = b[
        b.error.isna() & (b.band >= 0) & (b.cond == 'conflict') & b.site.isin(['image', 'answer'])
    ]
    R = {}
    if not len(b):
        return R
    nL = int(b.hi.max())
    bands = sorted(b.band.unique())
    entry = [float(b[b.band == k].lo.iloc[0]) / nL for k in bands]
    P = b.pivot_table(index='uid', columns=['site', 'band'], values='rec')
    g = b.drop_duplicates('uid').set_index('uid').g_clean.reindex(P.index)
    groups = {'image_wins': P[(g > 0).values], 'prior_wins': P[(g <= 0).values]}
    boots = {}
    for name, Q in groups.items():
        if len(Q) < 8:
            R[name] = dict(n=int(len(Q)))
            continue
        im = Q['image'][bands].values
        an = Q['answer'][bands].values
        cs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(Q), len(Q))
            cs.append(crossing(entry, np.nanmean(im[i], 0), np.nanmean(an[i], 0)))
        boots[name] = np.array(cs)
        R[name] = dict(
            n=int(len(Q)),
            image=[float(x) for x in np.nanmean(im, 0)],
            answer=[float(x) for x in np.nanmean(an, 0)],
            crossing=crossing(entry, np.nanmean(im, 0), np.nanmean(an, 0)),
            crossing_ci=ci(cs),
        )
    if len(boots) == 2:
        R['crossing_prior_minus_image'] = dict(
            diff=R['prior_wins']['crossing'] - R['image_wins']['crossing'],
            ci=ci(boots['prior_wins'] - boots['image_wins']),
        )
    R['entry'] = entry
    return R


tags = TAGS or sorted(
    os.path.basename(f)[len('outcomes_x_') : -len('.parquet')]
    for f in glob.glob(f'{D}/outcomes_x_*.parquet')
)
RES, L = {}, []
f2 = lambda x: 'nan' if x is None or not np.isfinite(x) else f'{x:.2f}'
f3 = lambda x: 'nan' if x is None or not np.isfinite(x) else f'{x:.3f}'
fc = lambda q, f=f2: f"[{f(q[0])}, {f(q[1])}]"
for tag in tags:
    R = RES.setdefault(tag, {})
    L.append(f'===== {tag} =====')
    try:
        R['readout'] = check_readout(tag)
        for src, r in R['readout'].items():
            L.append(
                f"  A readout, {src} (n={r['n']}, vision-win {r['vision_win']:.3f}): AUROC for the decision. prior alone {f2(r['prior']['auc'])} {fc(r['prior']['ci'])}; text-run lens at 0.625 {f2(r['text_lens_0.625']['auc'])}; "
                f"image-run lens at 0.5 / 0.625 / 0.75: {f2(r['lens_0.5']['auc'])} / {f2(r['lens_0.625']['auc'])} {fc(r['lens_0.625']['ci'])} / {f2(r['lens_0.75']['auc'])}"
            )
            L.append(
                f"      lens 0.625 minus prior {r['lens_0.625']['minus_first']['diff']:+.2f} {fc(r['lens_0.625']['minus_first']['ci'])}; image-run lens minus text-run lens (difference score) {f2(r['lens_0.625_minus_text_lens']['auc'])}; "
                f"cross-validated: prior {f2(r['cv_prior']['auc'])}, prior + text-run lens {f2(r['cv_prior_plus_text_lens']['auc'])}, prior + image-run lens {f2(r['cv_prior_plus_lens_0.625']['auc'])}; increment over the prior {r['increment_over_prior']['diff']:+.2f} {fc(r['increment_over_prior']['ci'])}"
            )
    except Exception as e:
        L.append(f'  A readout: {type(e).__name__}: {str(e)[:120]}')
    for f in sorted(glob.glob(f'{D}/objrest_x_{tag}*.parquet')):
        nm = os.path.basename(f)[len('objrest_x_') : -len('.parquet')]
        if nm != tag and not nm[len(tag) :].startswith(('_d', '_a')):
            continue
        try:
            r = check_objrest(f)
            R.setdefault('objrest', {})[nm] = r
            if 'reversed' in r:
                rv = r['reversed']
                g = lambda a: (f"{f3(rv[a]['rate'])} {fc(rv[a]['ci'], f3)}" if a in rv else 'n/a')
                L.append(
                    f"  B object edits, {nm}: image-wins reversed (n={r['n_image_wins']}). gray object {g('gray_object')}, rest {g('gray_rest')}, elsewhere {g('gray_random')}, whole {g('gray_all')}; blur object {g('blur_object')}, rest {g('blur_rest')}; noise object {g('noise_object')}, rest {g('noise_rest')}"
                )
                L.append(
                    '      paired differences: '
                    + '; '.join(
                        f"{k.replace('_', ' ')} {v['diff']:+.3f} {fc(v['ci'], f3)} (n={v['n']})"
                        for k, v in r['paired'].items()
                        if 'diff' in v
                    )
                )
        except Exception as e:
            L.append(f'  B object edits {nm}: {type(e).__name__}: {str(e)[:120]}')
    if os.path.exists(f'{D}/band_x_{tag}.parquet'):
        try:
            r = check_band(f'{D}/band_x_{tag}.parquet')
            R['band'] = r
            for nm in ('image_wins', 'prior_wins'):
                q = r.get(nm, {})
                if 'image' in q:
                    L.append(
                        f"  C band map, {nm} (n={q['n']}): crossing {f2(q['crossing'])} {fc(q['crossing_ci'])}; image site "
                        + ' '.join(f2(x) for x in q['image'])
                        + ' | answer '
                        + ' '.join(f2(x) for x in q['answer'])
                    )
                elif q:
                    L.append(f"  C band map, {nm}: n={q['n']} (too few)")
            if 'crossing_prior_minus_image' in r:
                L.append(
                    f"      crossing, prior-wins minus image-wins: {r['crossing_prior_minus_image']['diff']:+.2f} {fc(r['crossing_prior_minus_image']['ci'])}"
                )
        except Exception as e:
            L.append(f'  C band map: {type(e).__name__}: {str(e)[:120]}')
txt = '\n'.join(L)
print(txt)
open(f'{OUT}/{OUT_NAME}.txt', 'w').write(txt)
json.dump(RES, open(f'{OUT}/{OUT_NAME}.json', 'w'), indent=1, default=str)
print(f'\nmodels processed: {len(tags)}')
print('\nRUNNER_STATUS: done', flush=True)
