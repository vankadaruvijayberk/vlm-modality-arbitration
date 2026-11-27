"""Supp. Fig. 5: subspace sufficiency by dimension (a) and against controls (b), three LLaVA models.
(a) report_K_dimsweep_{nextm7b,llava15,bakllava}.txt (held-out halves; 216, 216, 217 items).
(b) the November reruns printed in Supp. E (LLaVA-1.5 416, BakLLaVA 419, LLaVA-NeXT 424 conflicts; cluster bootstrap over images).
Usage: python3 fig_supp_sufficiency.py out"""

import sys, numpy as np
import figstyle as S

S.use()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1]
M = ['LLaVA-NeXT', 'LLaVA-1.5', 'BakLLaVA']
COL = ['#0072B2', '#E69F00', '#009E73']
MK = ['o', 's', 'D']
DIM = [1, 4, 16, 64, 256, 1024]
A = {
    'LLaVA-NeXT': dict(
        full=0.677,
        pca=[
            (0.085, 0.045, 0.126),
            (0.131, 0.054, 0.217),
            (0.352, 0.193, 0.541),
            (0.536, 0.325, 0.777),
            (0.613, 0.371, 0.890),
            (0.639, 0.389, 0.922),
        ],
        rot=[0.000, -0.001, 0.000, -0.005, 0.006, 0.124],
    ),
    'LLaVA-1.5': dict(
        full=0.751,
        pca=[
            (0.033, 0.007, 0.057),
            (0.164, 0.094, 0.245),
            (0.411, 0.252, 0.603),
            (0.598, 0.377, 0.847),
            (0.655, 0.392, 0.946),
            (0.681, 0.398, 0.987),
        ],
        rot=[0.001, 0.002, 0.007, 0.022, 0.052, 0.143],
    ),
    'BakLLaVA': dict(
        full=0.715,
        pca=[
            (0.021, -0.027, 0.071),
            (0.186, 0.089, 0.290),
            (0.329, 0.178, 0.490),
            (0.562, 0.365, 0.786),
            (0.660, 0.431, 0.917),
            (0.679, 0.436, 0.934),
        ],
        rot=[-0.001, 0.002, 0.001, -0.006, 0.000, 0.058],
    ),
}
ARM = ['whole residual', 'fitted 256-D', 'random in span', 'next 256', 'outside block']
B = {
    'LLaVA-NeXT': [
        (0.695, 0.636, 0.746),
        (0.629, 0.568, 0.686),
        (0.170, 0.142, 0.199),
        (0.044, 0.030, 0.062),
        (0.012, 0.006, 0.018),
    ],
    'LLaVA-1.5': [
        (0.769, 0.721, 0.814),
        (0.687, 0.626, 0.750),
        (0.240, 0.206, 0.280),
        (0.075, 0.054, 0.102),
        (0.018, 0.010, 0.028),
    ],
    'BakLLaVA': [
        (0.730, 0.666, 0.787),
        (0.667, 0.598, 0.731),
        (0.171, 0.130, 0.211),
        (0.035, 0.013, 0.058),
        (-0.003, -0.013, 0.005),
    ],
}
W, H = S.FULL_W, 2.25
fig = plt.figure(figsize=(W, H))
bot, top = 0.72, 0.2
ax = S.ax_in(fig, 0.66, bot, 2.75, H - bot - top)
for i, m in enumerate(M):
    x = np.arange(len(DIM)) + (i - 1) * 0.09
    v = np.array(A[m]['pca'])
    ax.plot(
        [x[0] - 0.1, x[-1] + 0.1],
        [A[m]['full']] * 2,
        color=COL[i],
        lw=0.8,
        ls=(0, (4, 2)),
        zorder=1,
    )
    ax.plot(
        x, A[m]['rot'], color=COL[i], lw=0.8, ls=(0, (1, 1.5)), marker='x', ms=3, mew=0.8, zorder=2
    )
    ax.vlines(x, v[:, 1], v[:, 2], color=COL[i], lw=S.LW_CI, zorder=2)
    ax.plot(x, v[:, 0], color=COL[i], lw=S.LW, marker=MK[i], ms=3.6, mec='white', mew=0.4, zorder=3)
ax.set_xticks(range(len(DIM)))
ax.set_xticklabels(['1', '4', '16', '64', '256', '1,024'])
ax.set_xlabel('subspace dimension', labelpad=2)
ax.set_ylabel('share of the gray\nshift recovered')
ax.set_ylim(-0.08, 1.02)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
ax.axhline(0, color=S.INK, lw=0.5, zorder=0)
ax.grid(axis='y', color=S.GRID, lw=0.5)
ax.set_axisbelow(True)
S.letter(fig, 0.05, H - 0.14, 'a')
bx = S.ax_in(fig, 4.15, bot, W - 4.15 - 0.08, H - bot - top)
for j, arm in enumerate(ARM):
    if j % 2 == 0:
        bx.axvspan(j - 0.5, j + 0.5, color='#f3f3f3', lw=0, zorder=0)
    for i, m in enumerate(M):
        v, lo, hi = B[m][j]
        x = j + (i - 1) * 0.22
        bx.vlines([x], [lo], [hi], color=COL[i], lw=S.LW_CI, zorder=2)
        bx.plot(
            [x], [v], marker=MK[i], ms=4, color=COL[i], mec='white', mew=0.4, ls='none', zorder=3
        )
bx.set_xlim(-0.5, len(ARM) - 0.5)
bx.set_xticks(range(len(ARM)))
bx.set_xticklabels(
    ['whole\nresidual', 'fitted\n256-D', 'random\nin span', 'next\n256', 'outside\nblock']
)
bx.tick_params(axis='x', length=0)
bx.set_ylim(-0.08, 1.02)
bx.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
bx.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
bx.axhline(0, color=S.INK, lw=0.5, zorder=1)
bx.set_ylabel('share of the gray\nshift recovered')
bx.grid(axis='y', color=S.GRID, lw=0.5)
bx.set_axisbelow(True)
S.letter(fig, 3.62, H - 0.14, 'b')
h = [
    Line2D([], [], color=COL[i], marker=MK[i], ms=4, mec='white', mew=0.4, lw=S.LW, label=m)
    for i, m in enumerate(M)
]
h += [
    Line2D(
        [],
        [],
        color=S.SUB,
        lw=0.8,
        ls=(0, (1, 1.5)),
        marker='x',
        ms=3,
        mew=0.8,
        label='rotated control (a)',
    ),
    Line2D([], [], color=S.SUB, lw=0.8, ls=(0, (4, 2)), label='whole residual (a)'),
]
fig.legend(
    handles=h,
    loc='lower center',
    ncol=5,
    bbox_to_anchor=(0.5, 0.0),
    handletextpad=0.4,
    columnspacing=1.4,
    borderaxespad=0.2,
)
S.save(fig, OUT)
