# FD3_figdata: figure data, per-model pipeline and API runs (CPU)

# Config
NB = 2000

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
D = dict(made=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), nb=NB)
ERR = []


def r4(x):
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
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


def stat(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return dict(
        n=int(len(d)),
        mean=float(d.mean()),
        ci=boot_mean(d),
        frac_neg=float((d < 0).mean()),
        q=[float(x) for x in np.quantile(d, [0.1, 0.25, 0.5, 0.75, 0.9])],
    )


def guard(name, fn):
    try:
        fn()
    except Exception as e:
        ERR.append(f'{name}: {type(e).__name__}: {str(e)[:200]}')
        print('ERR', ERR[-1], flush=True)


def qwen():
    df = pd.read_parquet(f'{CACHE}/P2_qwen_edits.parquet')
    df = df[df.error.isna()]
    w = df.pivot_table(index='uid', columns='arm', values='gap')
    wv = df.pivot_table(index='uid', columns='arm', values='win', aggfunc='mean')
    D['qwen_edits'] = {
        a: dict(stat((w[a] - w['clean']).dropna().to_numpy()), win=float(wv[a].mean()))
        for a in w.columns
        if a != 'clean'
    }
    D['qwen_edits']['clean'] = dict(
        n=int(w['clean'].notna().sum()), gap=float(w['clean'].mean()), win=float(wv['clean'].mean())
    )


guard('qwen', qwen)


# per-model pipeline: object-level edits (localized_*_v1_<tag>.parquet). Paired shift against the clean row of the same item.
def localized():
    out = {}
    for f in sorted(glob.glob(f'{CACHE}/localized*_v1_*.parquet')):
        key = os.path.basename(f)[:-8]
        df = pd.read_parquet(f)
        df = df[df.error.isna()] if 'error' in df else df
        rec = dict(
            cols=list(df.columns),
            n_uid=int(df.uid.nunique()),
            uid_prefix=sorted({re.sub(r'[\d_]+$', '', str(u))[:12] for u in df.uid.unique()[:400]})[
                :8
            ],
            cells={},
        )
        if not {'family', 'level', 'region', 'gap'} <= set(df.columns):
            out[key] = rec
            continue
        clean = df[(df.family == 'clean')].groupby('uid').gap.mean()
        rec['clean'] = dict(
            n=int(len(clean)),
            gap=float(clean.mean()),
            win=float(df[df.family == 'clean'].groupby('uid').win_maxsum.mean().mean()),
        )
        for (fam, lev, reg), g in df[df.family != 'clean'].groupby(['family', 'level', 'region']):
            gg = g.groupby('uid').gap.mean()
            d = (gg - clean.reindex(gg.index)).dropna().to_numpy()
            if len(d) >= 5:
                rec['cells'][f'{fam}|{lev:g}|{reg}'] = stat(d)
        # paired inside minus outside
        rec['pairs'] = {}
        for (fam, lev), g in df[df.family != 'clean'].groupby(['family', 'level']):
            p = g.pivot_table(index='uid', columns='region', values='gap')
            if 'inside' in p and 'outside' in p:
                d = (p['inside'] - p['outside']).dropna().to_numpy()
                if len(d) >= 5:
                    rec['pairs'][f'{fam}|{lev:g}'] = stat(d)
        out[key] = rec
    D['localized'] = out


guard('localized', localized)


# names (and small text) of the result files of the per-model pipeline and of the API runs, to locate their numbers
def listing():
    top = sorted(os.listdir(CACHE))
    D['top_files'] = [
        f for f in top if re.search(r'fit|rule|dose|band|transport|heads|readout|H\d|report_', f)
    ][:400]
    fr = f'{CACHE}/runs/FR_frontier'
    D['frontier_files'] = {}
    if os.path.isdir(fr):
        for f in sorted(os.listdir(fr)):
            p = f'{fr}/{f}'
            sz = os.path.getsize(p) if os.path.isfile(p) else -1
            D['frontier_files'][f] = sz
        D['frontier_text'] = {
            f: open(f'{fr}/{f}').read()[:6000]
            for f in D['frontier_files']
            if f.endswith('.txt') or (f.endswith('.json') and D['frontier_files'][f] < 6000)
        }
        D['frontier_schema'] = {}
        for f in D['frontier_files']:
            if f.endswith('.parquet'):
                try:
                    df = pd.read_parquet(f'{fr}/{f}')
                    D['frontier_schema'][f] = dict(
                        shape=list(df.shape),
                        cols=list(df.columns),
                        head=json.loads(df.head(2).to_json(orient='records')),
                    )
                except Exception as e:
                    D['frontier_schema'][f] = str(e)[:100]


guard('listing', listing)


def reports():
    D['reports'] = {}
    for pat in (
        'report_H*',
        'report_*rule*',
        'report_*fit*',
        'report_*dose*',
        'report_*transport*',
        'report_*band*',
        'report_localized_*',
        'report_sizedose_*',
        'report_*heads*',
        'report_P1_*',
        'report_*readout*',
    ):
        for f in sorted(glob.glob(f'{CACHE}/{pat}'))[:12]:
            if os.path.getsize(f) < 9000:
                D['reports'][os.path.basename(f)] = open(f).read()[:4000]


guard('reports', reports)

D['errors'] = ERR
raw = json.dumps(r4(D), separators=(',', ':')).encode()
open(f'{XA}/figdata_extra.json', 'w').write(raw.decode())
print(
    'sections',
    {k: (len(v) if isinstance(v, (dict, list)) else v) for k, v in D.items()},
    'json bytes',
    len(raw),
    flush=True,
)
print('errors', ERR, flush=True)
