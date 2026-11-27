# U_basis_compare: principal angles and mean-vector content of the paper bases against the adapter-code bases (CPU)

# Config
PAIRS = [
    [
        'llava15',
        'runs/B_subspace_controls/bases_llava15.npz',
        'runs/B_subspace_controls/imgmeans_llava15.npz',
        'runs/X_arch/ssub_bases_x_llava15_x_f32.npz',
    ]
]  # tag, paper bases, paper image-token means, adapter-code bases
BLOCKS = [16, 20, 24]
KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
OUT_NAME = 'report_U_basis_compare.txt'

import os, json, numpy as np

LOCAL = os.environ.get('U_CACHE')
if LOCAL:
    CACHE = LOCAL
else:
    from google.colab import drive

    drive.mount('/content/drive')
    CACHE = '/content/drive/MyDrive/vlm-geometry-arbitration/data'
OUT_DIR = f'{CACHE}/runs/X_arch'
os.makedirs(OUT_DIR, exist_ok=True)


def orth(B):
    Q, R = np.linalg.qr(np.asarray(B, dtype=np.float64).T)
    return (Q * np.sign(np.diag(R))).T  # rows orthonormal, nested prefixes kept


def inside(D, V):
    """Share of the squared norm of the rows of V that lies in the row space of D (rows of D orthonormal)."""
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    return float(((V @ D.T) ** 2).sum() / (V**2).sum())


lines = [
    '===== U: the paper bases (B notebook, sprint captures) against the adapter-code bases (unit S), image-token subspace, per block =====',
    'overlap(A in B) = mean squared cosine of the top-k directions of A with the 256-D span of B (1 = contained, k/hidden = chance)',
]
for tag, pb, pm, px in PAIRS:
    zb = np.load(f'{CACHE}/{pb}')
    zx = np.load(f'{CACHE}/{px}')
    zm = np.load(f'{CACHE}/{pm}') if pm and os.path.exists(f'{CACHE}/{pm}') else None
    lines.append(f'--- {tag}: paper {pb} | adapter {px} ---')
    for L in BLOCKS:
        DB = orth(zb[f'decision_L{L}'].astype(np.float32))
        DX = orth(zx[f'decision_L{L}'].astype(np.float32))
        H = DB.shape[1]
        K = DB.shape[0]
        sv = np.linalg.svd(DB @ DX.T, compute_uv=False)
        c2_ = sv**2
        lines.append(
            f' block {L}: hidden {H}, k {K} | principal angles between the two {K}-D subspaces: mean cos^2 {c2_.mean():.3f} (chance {K / H:.3f}); cos > 0.99: {int((sv > 0.99).sum())}, > 0.9: {int((sv > 0.9).sum())}, > 0.5: {int((sv > 0.5).sum())}; smallest cos {sv.min():.3f}'
        )
        lines.append(
            '   k | top-k paper directions inside the adapter span | top-k adapter directions inside the paper span'
        )
        for k in KS:
            if k <= K:
                lines.append(f'   {k:4d} | {inside(DX, DB[:k]):.3f} | {inside(DB, DX[:k]):.3f}')
        for nm, D, z in (('paper', DB, zb), ('adapter', DX, zx)):
            if f'next_L{L}' in z.files:
                N = orth(z[f'next_L{L}'].astype(np.float32))
                other = DX if nm == 'paper' else DB
                lines.append(
                    f'   next-{K} block of the {nm} basis inside the other code\'s top-{K} span: {inside(other, N):.3f}'
                )
        mus = {}
        if zm is not None and f'mu_{L}' in zm.files:
            mus['paper mean (64 clean forwards)'] = zm[f'mu_{L}'].astype(np.float64)
        if f'mu_L{L}' in zx.files:
            mus['adapter mean'] = zx[f'mu_L{L}'].astype(np.float64)
        if len(mus) == 2:
            a, b = list(mus.values())
            lines.append(
                f'   mean image-token residual: |paper| {np.linalg.norm(a):.2f}, |adapter| {np.linalg.norm(b):.2f}, cosine {float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))):.4f}, |difference| / |paper| {np.linalg.norm(a - b) / np.linalg.norm(a):.4f}'
            )
        for mn, mu in mus.items():
            row = [
                f'   share of the squared norm of the {mn} inside: paper {K}-D {inside(DB, mu):.4f}, adapter {K}-D {inside(DX, mu):.4f}; by top-k (paper / adapter):'
            ]
            row.append(
                ', '.join(
                    f'k={k}: {inside(DB[:k], mu):.4f} / {inside(DX[:k], mu):.4f}'
                    for k in KS
                    if k <= K
                )
            )
            lines.append(' '.join(row))
            # what zeroing removes beyond setting to the mean: the mean's own component in the subspace, in units of the mean's norm
            lines.append(
                f'   norm of the mean\'s component removed by zeroing (and not by mean-ablation): paper {np.linalg.norm(DB @ mu):.2f}, adapter {np.linalg.norm(DX @ mu):.2f}'
            )
txt = '\n'.join(lines)
print(txt, flush=True)
open(f'{OUT_DIR}/{OUT_NAME}', 'w').write(txt)
