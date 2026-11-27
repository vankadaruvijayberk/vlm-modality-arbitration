# BQ_donor: band map with another donor against the gray band map (CPU)

NB = 2000

import os, json, re, glob, zlib, numpy as np, pandas as pd

LOCAL = os.environ.get('FD_ROOT')
if LOCAL:
    XA = LOCAL
else:
    from google.colab import drive

    drive.mount('/content/drive')
    XA = '/content/drive/MyDrive/vlm-geometry-arbitration/data/runs/X_arch'


def crossing(img, ans, x):
    d = np.asarray(img) - np.asarray(ans)
    for b in range(len(d)):
        if d[b] <= 0:
            return (
                float(x[0])
                if b == 0
                else float(x[b - 1] + (x[b] - x[b - 1]) * d[b - 1] / (d[b - 1] - d[b]))
            )
    return np.nan


def mats(path, cond):
    bd = pd.read_parquet(path)
    bd = bd[bd.error.isna() & (bd.band >= 0) & (bd.cond == cond)]
    P = {
        st: bd[bd.site == st].pivot_table(index='uid', columns='band', values='rec')
        for st in ('image', 'answer')
    }
    u = sorted(set(P['image'].index) & set(P['answer'].index))
    return u, P['image'].reindex(u).to_numpy(), P['answer'].reindex(u).to_numpy()


q = lambda v: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975)))
L = [
    '===== BQ: band map with another donor against the gray band map; crossing depth per model, 95% intervals over resamples of items (seeded per model) ====='
]
OUT = {}
for f in sorted(glob.glob(f'{XA}/bandsum_x_*_*.json')):
    m = re.search(r'bandsum_x_(.+)_((?:blur|noise)[0-9p]+)\.json', f)
    if not m:
        continue
    tag, donor = m.group(1), m.group(2)
    try:
        js = json.load(open(f))
        B = js['bands']
        nl = B[-1][1]
        x = [b[0] / nl for b in B]
        rng = np.random.default_rng(zlib.crc32(f'{tag}:{donor}'.encode()))
        g0 = json.load(open(f'{XA}/bandsum_x_{tag}.json'))
        R = dict(donor=donor, donor_px=js.get('donor_px'))
        for cond in ('conflict', 'agree'):
            ug, Ig, Ag = mats(f'{XA}/band_x_{tag}.parquet', cond)
            ub, Ib, Ab = mats(f'{XA}/band_x_{tag}_{donor}.parquet', cond)
            if min(len(ug), len(ub)) < 10:
                L.append(f'{tag} {donor} {cond}: too few items ({len(ug)}, {len(ub)})')
                continue
            pg, pb = crossing(np.nanmean(Ig, 0), np.nanmean(Ag, 0), x), crossing(
                np.nanmean(Ib, 0), np.nanmean(Ab, 0), x
            )
            G, Bb = [], []
            for _ in range(NB):
                i = rng.integers(0, len(ug), len(ug))
                G.append(crossing(np.nanmean(Ig[i], 0), np.nanmean(Ag[i], 0), x))
                j = rng.integers(0, len(ub), len(ub))
                Bb.append(crossing(np.nanmean(Ib[j], 0), np.nanmean(Ab[j], 0), x))
            G, Bb = np.array(G), np.array(Bb)
            dd = Bb - G
            com = sorted(set(ug) & set(ub))
            ig = [ug.index(u) for u in com]
            ib = [ub.index(u) for u in com]
            pd_, pci = np.nan, (np.nan, np.nan)
            if len(com) >= 10:
                pd_ = crossing(np.nanmean(Ib[ib], 0), np.nanmean(Ab[ib], 0), x) - crossing(
                    np.nanmean(Ig[ig], 0), np.nanmean(Ag[ig], 0), x
                )
                D = []
                for _ in range(NB):
                    k = rng.integers(0, len(com), len(com))
                    a, b = np.array(ig)[k], np.array(ib)[k]
                    D.append(
                        crossing(np.nanmean(Ib[b], 0), np.nanmean(Ab[b], 0), x)
                        - crossing(np.nanmean(Ig[a], 0), np.nanmean(Ag[a], 0), x)
                    )
                pci = q(np.array(D))
            cb = lambda s_: (s_.get(cond) or {}).get('crossover_band')
            R[cond] = dict(
                gray=pg,
                gray_ci=q(G),
                n_gray=len(ug),
                donor=pb,
                donor_ci=q(Bb),
                n_donor=len(ub),
                diff=pb - pg,
                diff_ci=q(dd),
                n_common=len(com),
                paired_diff=pd_,
                paired_ci=pci,
                band_gray=cb(g0['summary']),
                band_donor=cb(js['summary']),
            )
            L.append(
                f"{tag} {donor} {cond}: gray {pg:.3f} [{q(G)[0]:.3f}, {q(G)[1]:.3f}] (n {len(ug)}, band {cb(g0['summary'])}); {donor} {pb:.3f} [{q(Bb)[0]:.3f}, {q(Bb)[1]:.3f}] (n {len(ub)}, band {cb(js['summary'])}); "
                f"difference {pb - pg:+.3f} [{q(dd)[0]:+.3f}, {q(dd)[1]:+.3f}]; same items (n {len(com)}) {pd_:+.3f} [{pci[0]:+.3f}, {pci[1]:+.3f}]"
            )
        OUT[f'{tag}_{donor}'] = R
    except Exception as e:
        L.append(f'{tag} {donor}: FAILED {type(e).__name__}: {str(e)[:140]}')
open(f'{XA}/report_BQ_donor.txt', 'w').write('\n'.join(L))
json.dump(OUT, open(f'{XA}/bq_donor.json', 'w'), default=float)
print('\n'.join(L), flush=True)
