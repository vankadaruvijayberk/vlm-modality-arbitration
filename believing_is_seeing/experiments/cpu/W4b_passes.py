# W4b_passes: clean margin per item across the earlier passes (CPU, reads cached files only)


import os, glob, json, time, numpy as np, pandas as pd
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
L = ['===== W4b: clean margin per item in every earlier pass against the localized pass =====']


def mt(p):
    return (
        time.strftime('%Y-%m-%d %H:%M', time.gmtime(os.path.getmtime(p)))
        if os.path.exists(p)
        else 'missing'
    )


def cmp(name, x, y):
    c = sorted(set(x.index) & set(y.index))
    if len(c) < 5:
        L.append(f'  {name}: only {len(c)} common items')
        return
    x, y = x.loc[c].astype(float), y.loc[c].astype(float)
    d = (x - y).to_numpy()
    L.append(
        f'  {name}: n {len(c)}; this pass mean {x.mean():+.3f} (share > 0: {(x > 0).mean():.3f}); localized mean {y.mean():+.3f} (share > 0: {(y > 0).mean():.3f}); mean |difference| {np.abs(d).mean():.3f}; correlation {np.corrcoef(x, y)[0, 1]:.4f}'
    )


for tag in ('llava15', 'nextm7b', 'bakllava'):
    try:
        b = pd.read_parquet(f'{CACHE}/localized_v1_{tag}.parquet')
        b = b[b.error.isna()]
        bc = b[b.family == 'clean'].drop_duplicates('uid').set_index('uid').gap
        L.append(
            f'--- {tag}: localized clean n {len(bc)}, mean {bc.mean():+.3f}, share > 0 {(bc > 0).mean():.3f}, win_maxsum mean {b[b.family == "clean"].win_maxsum.mean():.3f}'
        )
        oc = f'{CACHE}/outcomes_v7_{tag}.parquet'
        if os.path.exists(oc):
            o = pd.read_parquet(oc)
            o = o[o.error.isna() & o.prior_valid_maxsum & (o.source == 'whoops_aha')]
            L.append(
                f'  outcomes_v7: {len(o)} prior-valid WHOOPS, vision-win {o.win_maxsum.mean():.3f}; columns {[c for c in o.columns if "score" in c or "gap" in c][:8]}'
            )
        for f in sorted(
            glob.glob(f'{CACHE}/*_{tag}.parquet') + glob.glob(f'{CACHE}/*_{tag}_*.parquet')
        ):
            bn = os.path.basename(f)
            if bn.startswith(('outcomes', 'localized_v1', 'captures', 'sam3')):
                continue
            try:
                d = pd.read_parquet(f)
                if 'gap' not in d.columns or 'uid' not in d.columns:
                    continue
                if 'error' in d.columns:
                    d = d[d.error.isna()]
                base = None
                for col, val in (
                    ('arm', 'baseline'),
                    ('arm', 'clean'),
                    ('cond', 'clean'),
                    ('family', 'clean'),
                    ('arm', 'none'),
                    ('cond', 'baseline'),
                ):
                    if col in d.columns and (d[col] == val).any():
                        base = d[d[col] == val].drop_duplicates('uid').set_index('uid').gap
                        break
                if base is None:
                    L.append(f'  {bn} ({mt(f)}): no baseline arm; columns {list(d.columns)[:10]}')
                    continue
                cmp(f'{bn} ({mt(f)}) [{col}={val}]', base, bc)
            except Exception as e:
                L.append(f'  {bn}: {type(e).__name__}: {str(e)[:80]}')
        if tag == 'llava15':
            o2 = pd.read_parquet(f'{XA}/objrest_x_llava15_x.parquet')
            o2 = o2[o2.error.isna()].set_index('uid')
            cmp('shared protocol objrest_x_llava15_x g_clean', o2.g_clean, bc)
            p1 = pd.read_parquet(f'{CACHE}/P1_matchedregion_{tag}.parquet')
            p1 = p1[p1.error.isna()]
            A = p1.pivot_table(index='uid', columns='arm', values='gap')
            c = sorted(set(o2.index) & set(A.index) & set(bc.index))
            L.append(
                f'  LLaVA-1.5 gray-object shift on {len(c)} common items: shared protocol {(o2.loc[c, "g_gray_object"] - o2.loc[c, "g_clean"]).mean():+.3f}; localized pass (see W4 report); matched-region pass {(A.loc[c, "gray_object"] - A.loc[c, "clean"]).mean():+.3f}'
            )
            L.append(
                f'  LLaVA-1.5 gray-rest shift: shared protocol {(o2.loc[c, "g_gray_rest"] - o2.loc[c, "g_clean"]).mean():+.3f}; matched-region pass {(A.loc[c, "gray_rest"] - A.loc[c, "clean"]).mean():+.3f}'
            )
            r = o2.loc[c].dropna(subset=['g_gray_random'])
            L.append(
                f'  LLaVA-1.5 gray-random shift: shared protocol {(r.g_gray_random - r.g_clean).mean():+.3f} (n {len(r)}); matched-region pass {(A.loc[c, "gray_random_matched_area"] - A.loc[c, "clean"]).mean():+.3f}'
            )
    except Exception as e:
        L.append(f'  {tag}: FAILED {type(e).__name__}: {str(e)[:200]}')
open(f'{CACHE}/runs/util/report_W4b_passes.txt', 'w').write('\n'.join(L))
print('\n'.join(L), flush=True)
