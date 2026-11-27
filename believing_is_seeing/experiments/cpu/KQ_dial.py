# KQ_dial: dial summary with paired intervals; crossing difference (CPU)

NB = 2000
ONLY = globals().get(
    'ONLY', 'llama32v11b,gemma3_12b,qwen25vl7b'
)  # comma-separated substrings of model keys (dial) or band tags (crossing); empty = everything
CROSS = globals().get(
    'CROSS', '_l'
)  # substring filter for the crossing lines when ONLY is set ('' = none)

import os, json, re, glob, numpy as np, pandas as pd

LOCAL = os.environ.get('FD_ROOT')
if LOCAL:
    XA = LOCAL
else:
    from google.colab import drive

    drive.mount('/content/drive')
    XA = '/content/drive/MyDrive/vlm-geometry-arbitration/data/runs/X_arch'
rng = np.random.default_rng(0)


def bci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (float('nan'), float('nan'))
    m = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return (float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)))


pc = lambda x: 'nan' if x is None or not np.isfinite(x) else f'{100 * x:.1f}'
L = [
    '===== KQ: dial summary per model (unit K) with paired closed-loop intervals; crossing depth, prior-agreeing minus conflict ====='
]
OUT = dict(dial={}, cross={})
_only = [o.strip() for o in str(ONLY).split(',') if o.strip()]
for f in sorted(glob.glob(f'{XA}/dial_x_*.parquet')):
    key = re.search(r'dial_x_(.+)\.parquet', f).group(1)
    if _only and not any(o in key for o in _only):
        continue
    try:
        js = json.load(open(f[:-8] + '.json')) if os.path.exists(f[:-8] + '.json') else None
        if js is None:
            L.append(f'{key}: still running (no summary file)')
            continue
        df = pd.read_parquet(f)
        tag = re.sub(r'(_xattn)?(_grad)?$', '', key)
        Lg = js['gate_layer']
        oc = pd.read_parquet(f'{XA}/outcomes_x_{tag}.parquet')
        oc = oc[oc.lens_img.notna()].drop_duplicates('uid')
        lens = {u: float(v[Lg - 1]) for u, v in zip(oc.uid, oc.lens_img) if len(v) >= Lg}
        L.append(
            f"{key}: gate layer {Lg} of {js['n_layers']} ({js['gate_from']}); {js['heads_at_or_past_gate']} of {len(js['top'])} heads past it; random sets {len(js['sets'])}; errors {js['errors']}"
        )
        R = {}
        for kind, dk in df.groupby('kind'):
            t1 = dk[(dk.set == 'top')]
            g0 = t1.drop_duplicates('uid').set_index('uid').g0
            img = g0 > 0
            s = f"  {kind}: n {len(g0)} ({int(img.sum())} image-wins, {int((~img).sum())} prior-wins), clean vision-win {img.mean():.3f}"
            L.append(s)
            R[kind] = {}
            for gm in sorted(dk.gamma.unique()):
                if gm not in (2.0, 3.0, 5.0):
                    continue
                d = dk[dk.gamma == gm]
                W = d.pivot_table(index='uid', columns='set', values='g').reindex(g0.index)
                top = W['top'].to_numpy()
                b0 = g0.to_numpy()
                iw = b0 > 0
                pw = ~iw
                rs = [c for c in W.columns if c != 'top']
                rev = float((top[pw] > 0).mean()) if pw.any() else float('nan')
                rci = bci((top[pw] > 0).astype(float)) if pw.any() else (float('nan'),) * 2
                rr = (
                    [float((W[c].to_numpy()[pw] > 0).mean()) for c in rs]
                    if pw.any()
                    else [float('nan')]
                )
                lost = float((top[iw] < 0).mean()) if iw.any() else float('nan')
                rl = (
                    [float((W[c].to_numpy()[iw] < 0).mean()) for c in rs]
                    if iw.any()
                    else [float('nan')]
                )
                gate = np.array([lens.get(u, np.nan) for u in g0.index]) < 0
                gg = np.where(gate, top, b0)
                dall = (top > 0).astype(float) - (b0 > 0)
                dg = (gg > 0).astype(float) - (b0 > 0)
                ca, cg = bci(dall), bci(dg)
                dm = float((top - b0).mean())
                dmp = float((top - b0)[pw].mean()) if pw.any() else float('nan')
                R[kind][f'{gm:g}'] = dict(
                    pw_rev=rev,
                    pw_rev_ci=rci,
                    pw_rev_rand=[min(rr), max(rr)],
                    iw_lost=lost,
                    iw_lost_rand=[min(rl), max(rl)],
                    dvw=float(dall.mean()),
                    dvw_ci=ca,
                    gated_dvw=float(dg.mean()),
                    gated_dvw_ci=cg,
                    gate_rate=float(gate.mean()),
                    dmargin=dm,
                    dmargin_pw=dmp,
                )
                L.append(
                    f"    g{gm:g}: prior-wins reversed {pc(rev)} [{pc(rci[0])}, {pc(rci[1])}] (rand {pc(min(rr))}-{pc(max(rr))}); image-wins lost {pc(lost)} (rand {pc(min(rl))}-{pc(max(rl))}); margin {dm:+.2f} (prior-wins {dmp:+.2f}); vision-win change, every item {100 * dall.mean():+.1f} [{100 * ca[0]:+.1f}, {100 * ca[1]:+.1f}] pts; closed loop {100 * dg.mean():+.1f} [{100 * cg[0]:+.1f}, {100 * cg[1]:+.1f}] pts"
                )
        OUT['dial'][key] = R
    except Exception as e:
        L.append(f'{key}: FAILED {type(e).__name__}: {str(e)[:140]}')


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


L.append(
    '--- crossing depth: conflict, prior-agreeing, difference (agreeing minus conflict), 95% intervals over independent resamples of items'
)
for f in sorted(glob.glob(f'{XA}/bandsum_x_*.json')):
    tag = re.search(r'bandsum_x_(.+)\.json', f).group(1)
    if _only and not (CROSS and CROSS in tag):
        continue
    if re.search(r'_(blur|noise)[0-9p]+$', tag):
        continue
    try:
        js = json.load(open(f))
        B = js['bands']
        nl = B[-1][1]
        x = [b[0] / nl for b in B]
        bd = pd.read_parquet(f'{XA}/band_x_{tag}.parquet')
        bd = bd[bd.error.isna() & (bd.band >= 0)]
        M = {}
        for cond in ('conflict', 'agree'):
            k = bd[bd.cond == cond]
            P = {
                st: k[k.site == st].pivot_table(index='uid', columns='band', values='rec')
                for st in ('image', 'answer')
            }
            u = sorted(set(P['image'].index) & set(P['answer'].index))
            M[cond] = (P['image'].reindex(u).to_numpy(), P['answer'].reindex(u).to_numpy())
        if min(len(M['conflict'][0]), len(M['agree'][0])) < 10:
            L.append(f'{tag}: too few items')
            continue
        pt = {c: crossing(np.nanmean(M[c][0], 0), np.nanmean(M[c][1], 0), x) for c in M}
        bs = {c: [] for c in M}
        for _ in range(NB):
            for c in M:
                ix = rng.integers(0, len(M[c][0]), len(M[c][0]))
                bs[c].append(crossing(np.nanmean(M[c][0][ix], 0), np.nanmean(M[c][1][ix], 0), x))
        A, C = np.array(bs['agree']), np.array(bs['conflict'])
        dd = A - C
        ok = np.isfinite(dd)
        q = lambda v: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975)))
        OUT['cross'][tag] = dict(
            conflict=pt['conflict'],
            conflict_ci=q(C),
            n_conflict=len(M['conflict'][0]),
            agree=pt['agree'],
            agree_ci=q(A),
            n_agree=len(M['agree'][0]),
            diff=pt['agree'] - pt['conflict'],
            diff_ci=q(dd[ok]),
        )
        L.append(
            f"{tag}: conflict {pt['conflict']:.3f} [{q(C)[0]:.3f}, {q(C)[1]:.3f}] (n {len(M['conflict'][0])}); agreeing {pt['agree']:.3f} [{q(A)[0]:.3f}, {q(A)[1]:.3f}] (n {len(M['agree'][0])}); difference {pt['agree'] - pt['conflict']:+.3f} [{q(dd[ok])[0]:+.3f}, {q(dd[ok])[1]:+.3f}]"
        )
    except Exception as e:
        L.append(f'{tag}: FAILED {type(e).__name__}: {str(e)[:140]}')
open(f'{XA}/report_KQ_only.txt' if _only else f'{XA}/report_KQ_dial.txt', 'w').write('\n'.join(L))
json.dump(OUT, open(f'{XA}/kq_only.json' if _only else f'{XA}/kq_dial.json', 'w'), default=float)
print('\n'.join(L)[:3000], flush=True)
