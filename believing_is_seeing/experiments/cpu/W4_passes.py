# W4_passes: per-item comparison of two earlier object-edit passes (CPU, reads cached files only)


import os, glob, json, time, numpy as np, pandas as pd
from google.colab import drive

drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
XA = f'{CACHE}/runs/X_arch'
L = ['===== W4: matched-region pass (P1) against the localized pass, per item =====']


def mt(p):
    return (
        time.strftime('%Y-%m-%d %H:%M', time.gmtime(os.path.getmtime(p)))
        if os.path.exists(p)
        else 'missing'
    )


for tag in ('llava15', 'nextm7b', 'bakllava'):
    try:
        p1 = f'{CACHE}/P1_matchedregion_{tag}.parquet'
        lo = f'{CACHE}/localized_v1_{tag}.parquet'
        L.append(f'--- {tag}: P1 file {mt(p1)} UTC; localized file {mt(lo)} UTC')
        a = pd.read_parquet(p1)
        a = a[a.error.isna()]
        b = pd.read_parquet(lo)
        b = b[b.error.isna()]
        L.append(
            f'  P1 arms {dict(a.arm.value_counts())}; localized rows {len(b)}, families {sorted(b.family.unique())}'
        )
        A = a.pivot_table(index='uid', columns='arm', values='gap')
        bc = b[b.family == 'clean'].set_index('uid').gap
        bi = (
            b[(b.family == 'saturation') & (b.level == 0.0) & (b.region == 'inside')]
            .set_index('uid')
            .gap
        )
        bo = (
            b[(b.family == 'saturation') & (b.level == 0.0) & (b.region == 'outside')]
            .set_index('uid')
            .gap
        )
        c = sorted(set(A.index) & set(bc.index) & set(bi.index) & set(bo.index))
        A = A.loc[c]
        bc, bi, bo = bc.loc[c], bi.loc[c], bo.loc[c]
        L.append(
            f'  common items {len(c)} (P1 {len(a.uid.unique())}, localized {len(b.uid.unique())})'
        )

        def cmp(name, x, y):
            d = (x - y).to_numpy()
            L.append(
                f'  {name}: P1 mean {x.mean():+.3f}, localized mean {y.mean():+.3f}, mean difference {d.mean():+.3f}, mean |difference| {np.abs(d).mean():.3f}, max |difference| {np.abs(d).max():.3f}, share with |difference| > 0.05: {(np.abs(d) > 0.05).mean():.3f}, correlation {np.corrcoef(x, y)[0, 1]:.4f}'
            )

        cmp('clean gap', A['clean'], bc)
        cmp('gray-object gap (raw)', A['gray_object'], bi)
        cmp('gray-rest gap (raw)', A['gray_rest'], bo)
        cmp('object shift (edit minus own clean)', A['gray_object'] - A['clean'], bi - bc)
        cmp('rest shift (edit minus own clean)', A['gray_rest'] - A['clean'], bo - bc)
        L.append(
            f'  P1 object shift against the LOCALIZED clean: {(A["gray_object"] - bc).mean():+.3f}; localized object shift against the P1 clean: {(bi - A["clean"]).mean():+.3f}'
        )
        if 'area' in a.columns:
            L.append(
                f'  P1 object area fraction median {a.groupby("uid").area.first().median():.3f}; localized obj_frac median {b.groupby("uid").obj_frac.first().median():.3f}'
            )
        dd = A['clean'] - bc
        worst = dd.abs().sort_values(ascending=False).head(5)
        L.append(
            '  largest clean differences: '
            + '; '.join(
                f'{u}: P1 {A.loc[u, "clean"]:+.2f} vs localized {bc.loc[u]:+.2f}'
                for u in worst.index
            )
        )
    except Exception as e:
        L.append(f'  {tag}: FAILED {type(e).__name__}: {str(e)[:200]}')
L.append('--- shared-notebook files for LLaVA-1.5 (X_arch)')
for f in sorted(glob.glob(f'{XA}/*llava15_x*.parquet')):
    try:
        d = pd.read_parquet(f)
        L.append(
            f'  {os.path.basename(f)}: {len(d)} rows, columns {list(d.columns)[:14]}, modified {mt(f)}'
        )
        for col in ('arm', 'cond', 'edit'):
            if col in d.columns and d[col].nunique() < 40:
                L.append(f'     {col}: {sorted(map(str, d[col].unique()))[:40]}')
    except Exception as e:
        L.append(f'  {os.path.basename(f)}: {type(e).__name__}')
# shared notebook object edits against both earlier passes, if the file has a gray object arm
for f in sorted(
    glob.glob(f'{XA}/obj*_x_llava15_x*.parquet')
    + glob.glob(f'{XA}/edit*_x_llava15_x*.parquet')
    + glob.glob(f'{XA}/e_x_llava15_x*.parquet')
):
    try:
        d = pd.read_parquet(f)
        L.append(f'--- {os.path.basename(f)} head:')
        L.append(d.head(8).to_string()[:1500])
    except Exception as e:
        L.append(f'  {type(e).__name__}')
os.makedirs(f'{CACHE}/runs/util', exist_ok=True)
open(f'{CACHE}/runs/util/report_W4_passes.txt', 'w').write('\n'.join(L))
print('\n'.join(L), flush=True)
