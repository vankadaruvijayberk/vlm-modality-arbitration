# FD2_figdata: figure data from the cached result files (CPU)

# Config
NB = 2000  # bootstrap replicates

import os, json, re, glob, time, numpy as np, pandas as pd

LOCAL = os.environ.get('FD_ROOT')
if LOCAL:
    ROOT = LOCAL
else:
    from google.colab import drive

    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
os.makedirs(XA, exist_ok=True)
rng = np.random.default_rng(0)
D = dict(made=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), nb=NB, notes={})
ERR = []


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def boot_mean(v, n=NB):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return [None, None]
    idx = rng.integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def guard(name, fn):
    try:
        fn()
    except Exception as e:
        ERR.append(f'{name}: {type(e).__name__}: {str(e)[:200]}')
        print('ERR', ERR[-1], flush=True)


# A. object-size dose: paired shift against the original image (scale 0), three LLaVA models
def size_dose():
    out = {}
    for f in sorted(glob.glob(f'{CACHE}/sizedose_v1_*.parquet')):
        tag = re.search(r'sizedose_v1_(.+)\.parquet', f).group(1)
        df = pd.read_parquet(f)
        df = df[df.error.isna()] if 'error' in df else df
        w = df.pivot_table(index='uid', columns='scale', values='gap')
        wv = df.pivot_table(index='uid', columns='scale', values='win_maxsum', aggfunc='mean')
        w = w.dropna()
        rows = []
        for s in [c for c in w.columns if c != 0.0]:
            d = (w[s] - w[0.0]).to_numpy()
            rows.append(
                dict(
                    scale=float(s),
                    n=int(len(d)),
                    mean=float(d.mean()),
                    ci=boot_mean(d),
                    frac_neg=float((d < 0).mean()),
                    q=[float(x) for x in np.quantile(d, [0.1, 0.25, 0.5, 0.75, 0.9])],
                    win=float(wv[s].mean()) if s in wv else None,
                )
            )
        e = (w[1.5] - w[0.5]).to_numpy() if 1.5 in w and 0.5 in w else None
        out[tag] = dict(
            n=int(len(w)),
            gap_orig=float(w[0.0].mean()),
            win_orig=float(wv[0.0].mean()),
            rows=rows,
            enlarge_minus_recomposite={
                str(s): dict(
                    mean=float((w[s] - w[1.0]).mean()), ci=boot_mean((w[s] - w[1.0]).to_numpy())
                )
                for s in (1.25, 1.5)
                if s in w and 1.0 in w
            },
            shrink_minus_recomposite={
                str(s): dict(
                    mean=float((w[s] - w[1.0]).mean()), ci=boot_mean((w[s] - w[1.0]).to_numpy())
                )
                for s in (0.5, 0.75)
                if s in w and 1.0 in w
            },
        )
    D['sizedose'] = out


guard('sizedose', size_dose)


def qwen_edits():
    f = f'{CACHE}/P2_qwen_edits.parquet'
    df = pd.read_parquet(f)
    df = df[df.error.isna()]
    w = df.pivot_table(index='uid', columns='arm', values='gap')
    arms = list(w.columns)
    base = next((a for a in arms if a in ('clean', 'orig', 'original', 'none')), None)
    out = dict(arms=arms, base=base, n=int(len(w)), rows={})
    for a in arms:
        v = w[a].dropna()
        rec = dict(n=int(len(v)), gap=float(v.mean()))
        if base and a != base:
            d = (w[a] - w[base]).dropna().to_numpy()
            rec.update(n_pair=int(len(d)), mean=float(d.mean()), ci=boot_mean(d))
        out['rows'][a] = rec
    try:
        out['report'] = open(f'{CACHE}/report_P2_qwen_edits.txt').read()[:1500]
    except Exception:
        pass
    D['qwen_edits'] = out


guard('qwen_edits', qwen_edits)


# B. band maps: summaries as saved, plus crossing depth with a bootstrap interval over items
def crossing(img, ans, x):
    d = np.asarray(img) - np.asarray(ans)
    for b in range(len(d)):
        if d[b] <= 0:
            if b == 0:
                return float(x[0])
            return float(x[b - 1] + (x[b] - x[b - 1]) * d[b - 1] / (d[b - 1] - d[b]))
    return None


def bands():
    out = {}
    for f in sorted(glob.glob(f'{XA}/bandsum_x_*.json')):
        tag = re.search(r'bandsum_x_(.+)\.json', f).group(1)
        js = json.load(open(f))
        B = js['bands']
        nl = B[-1][1]
        x = [b[0] / nl for b in B]
        rec = dict(
            bands=B,
            n_layers=nl,
            selftest=js.get('selftest'),
            n_screened=js['summary'].get('n_screened'),
            n_kept=js['summary'].get('n_kept'),
            cond={},
        )
        pq = f'{XA}/band_x_{tag}.parquet'
        bd = pd.read_parquet(pq) if os.path.exists(pq) else None
        for cond in ('conflict', 'agree'):
            s = js['summary'].get(cond)
            if not s:
                continue
            img = [r['image'] for r in s['rows']]
            ans = [r['answer'] for r in s['rows']]
            c = dict(
                n=s.get('n_items'),
                image=img,
                image_ci=[r['image_ci'] for r in s['rows']],
                answer=ans,
                answer_ci=[r['answer_ci'] for r in s['rows']],
                crossover_band=s.get('crossover_band'),
                crossing=crossing(img, ans, x),
            )
            if bd is not None:
                k = bd[bd.error.isna() & (bd.band >= 0) & (bd.cond == cond)]
                P = {
                    st: k[k.site == st].pivot_table(index='uid', columns='band', values='rec')
                    for st in ('image', 'answer')
                }
                uids = sorted(set(P['image'].index) & set(P['answer'].index))
                if len(uids) >= 10:
                    I = P['image'].reindex(uids).to_numpy()
                    A_ = P['answer'].reindex(uids).to_numpy()
                    cs = []
                    for _ in range(NB):
                        ix = rng.integers(0, len(uids), len(uids))
                        cv = crossing(np.nanmean(I[ix], 0), np.nanmean(A_[ix], 0), x)
                        if cv is not None:
                            cs.append(cv)
                    c['crossing_boot'] = dict(
                        n_items=len(uids),
                        n_ok=len(cs),
                        ci=(
                            [float(np.quantile(cs, 0.025)), float(np.quantile(cs, 0.975))]
                            if len(cs) > 50
                            else None
                        ),
                        sd=float(np.std(cs)) if cs else None,
                        point_from_rows=crossing(np.nanmean(I, 0), np.nanmean(A_, 0), x),
                    )
            rec['cond'][cond] = c
        out[tag] = rec
    D['band'] = out


guard('band', bands)


# C. rule fits, D. object edits, G. readout, F. heads: saved summaries, trimmed
def small(o, cap=900):
    if isinstance(o, dict):
        return {
            k: small(v, cap)
            for k, v in o.items()
            if len(json.dumps(v, default=str)) <= cap or isinstance(v, dict)
        }
    return o


def summaries():
    D['fit'] = {
        re.search(r'fit_x_(.+)\.json', f).group(1): small(json.load(open(f)), 1500)
        for f in sorted(glob.glob(f'{XA}/fit_x_*.json'))
    }
    D['objrest'] = {
        re.search(r'objrest_x_(.+)\.json', f).group(1): json.load(open(f))
        for f in sorted(glob.glob(f'{XA}/objrest_x_*.json'))
    }
    D['readout'] = {
        re.search(r'readout_x_(.+)\.json', f).group(1): json.load(open(f))
        for f in sorted(glob.glob(f'{XA}/readout_x_*.json'))
    }
    D['heads'] = {
        re.search(r'heads_x_(.+)\.json', f).group(1): small(json.load(open(f)), 700)
        for f in sorted(glob.glob(f'{XA}/heads_x_*.json'))
    }


guard('summaries', summaries)


# paired object-minus-rest differences with intervals (the test the text states), from the per-item rows
def objrest_pairs():
    out = {}
    for f in sorted(glob.glob(f'{XA}/objrest_x_*.parquet')):
        tag = re.search(r'objrest_x_(.+)\.parquet', f).group(1)
        df = pd.read_parquet(f)
        df = df[df.error.isna()]
        rec = dict(n=int(len(df)))
        for ed in ('gray', 'blur', 'noise'):
            o, r_ = f'g_{ed}_object', f'g_{ed}_rest'
            if o in df and r_ in df:
                do = (df[o] - df.g_clean).to_numpy()
                dr = (df[r_] - df.g_clean).to_numpy()
                d = do - dr
                rec[ed] = dict(
                    object=float(np.nanmean(do)),
                    object_ci=boot_mean(do),
                    rest=float(np.nanmean(dr)),
                    rest_ci=boot_mean(dr),
                    diff=float(np.nanmean(d)),
                    diff_ci=boot_mean(d),
                )
        if 'g_gray_random' in df:
            d = (df.g_gray_random - df.g_clean).to_numpy()
            rec['gray_random'] = dict(
                mean=float(np.nanmean(d)), ci=boot_mean(d), n=int(np.isfinite(d).sum())
            )
        if 'g_gray_all' in df:
            d = (df.g_gray_all - df.g_clean).to_numpy()
            rec['gray_all'] = dict(mean=float(np.nanmean(d)), ci=boot_mean(d))
        out[tag] = rec
    D['objrest_pairs'] = out


guard('objrest_pairs', objrest_pairs)


# E. dose curves: vision-win rate by level with a cluster bootstrap over items, and the clean rate on the same items
def doses():
    out = {}
    for f in sorted(glob.glob(f'{XA}/dose_x_*.parquet')):
        dtag = re.search(r'dose_x_(.+)\.parquet', f).group(1)
        df = pd.read_parquet(f)
        df = df[df.error.isna() & (df.family != 'all')]
        if not len(df):
            continue
        tag = (
            df.tag.iloc[0]
            if 'tag' in df
            else re.sub(r'(_d\d+|_a\d+)?(_vilp|_visual_counterfact)?$', '', dtag)
        )
        oc = f'{XA}/outcomes_x_{tag}.parquet'
        clean = None
        if os.path.exists(oc):
            o = (
                pd.read_parquet(oc)[['uid', 'win_maxsum']]
                .drop_duplicates('uid')
                .set_index('uid')
                .win_maxsum
            )
        uids = sorted(df.uid.unique())
        rec = dict(tag=tag, n=len(uids), fam={})
        if os.path.exists(oc):
            cv = o.reindex(uids).astype(float).to_numpy()
            rec['clean'] = dict(rate=float(np.nanmean(cv)), ci=boot_mean(cv))
        for fam, g in df.groupby('family'):
            W = g.pivot_table(
                index='uid', columns='level', values='win_maxsum', aggfunc='mean'
            ).reindex(uids)
            lv = [float(c) for c in W.columns]
            M = W.to_numpy().astype(float)
            ix = rng.integers(0, len(uids), (NB, len(uids)))
            bs = np.nanmean(M[ix], 1)
            rec['fam'][fam] = dict(
                levels=lv,
                rate=[float(v) for v in np.nanmean(M, 0)],
                lo=[float(v) for v in np.quantile(bs, 0.025, 0)],
                hi=[float(v) for v in np.quantile(bs, 0.975, 0)],
            )
            if os.path.exists(oc):
                dd = M - cv[:, None]
                bd_ = np.nanmean(dd[ix], 1)
                rec['fam'][fam].update(
                    delta=[float(v) for v in np.nanmean(dd, 0)],
                    delta_lo=[float(v) for v in np.quantile(bd_, 0.025, 0)],
                    delta_hi=[float(v) for v in np.quantile(bd_, 0.975, 0)],
                )
        out[dtag] = rec
    D['dose'] = out


guard('dose', doses)


# outcomes: prior-valid counts and vision-win by source
def outcomes():
    out = {}
    for f in sorted(glob.glob(f'{XA}/outcomes_x_*.parquet')):
        tag = re.search(r'outcomes_x_(.+)\.parquet', f).group(1)
        o = pd.read_parquet(f)
        o = o[o.error.isna()]
        out[tag] = {
            src: dict(
                n=int(len(g)),
                valid=int(g.prior_valid_maxsum.astype(bool).sum()),
                vision_win=float(g[g.prior_valid_maxsum.astype(bool)].win_maxsum.mean()),
            )
            for src, g in o.groupby('source')
        }
    D['outcomes'] = out


guard('outcomes', outcomes)

D['errors'] = ERR
raw = json.dumps(r4(D), separators=(',', ':')).encode()
open(f'{XA}/figdata_main.json', 'w').write(raw.decode())
print(
    'sections',
    {
        k: (len(v) if isinstance(v, (dict, list)) else v)
        for k, v in D.items()
        if k not in ('notes',)
    },
    'json bytes',
    len(raw),
    flush=True,
)
print('errors', ERR, flush=True)
