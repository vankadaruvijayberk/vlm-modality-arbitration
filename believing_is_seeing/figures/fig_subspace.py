"""Fig. 5: what the image tokens carry.
(a) sufficiency against the share of variance held; (b) removal by dimension at the image tokens; (c) the same at the answer
position; (d) the subspace on other designs.
Data: sub_data.json (per-model values from report_B_subspace_<model>.txt and report_B_necessity_<model>*.txt) and
sub_tables.json (the values of Supp. tables archsub, archsubmean and imgablate).
Usage: python3 fig_subspace.py [sub_data.json] [sub_tables.json] [out]"""

import json, sys, numpy as np
import figstyle as S

S.use()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'sub_data.json'))
K = np.array(D['k'])
M = D['models']
T = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'sub_tables.json'))
out = sys.argv[3] if len(sys.argv) > 3 else 'fig_subspace'
W, H = S.FULL_W, 2.76
fig = plt.figure(figsize=(W, H))
MK = {'LLaVA-NeXT': 's', 'LLaVA-1.5': 'o', 'BakLLaVA': 'D'}
Y0, ROW_H, GAP = 0.36, 0.84, 0.13  # two rows of small multiples
YTOP = Y0 + 2 * ROW_H + GAP  # top of the data area (2.28 in)

# (a) sufficiency against the share of variance held (log-log: proportional is the diagonal)
AX, AW = 0.42, 1.08
ax = S.ax_in(fig, AX, Y0, AW, YTOP - Y0)
xs = np.logspace(-3.3, 0.05, 100)
ax.plot(xs, xs, color=S.MUTE, lw=0.6, ls=(0, (2, 2)), zorder=1)
full = [m['suff']['full'][1] for m in M]
ax.axhspan(min(full), max(full), color=S.CTRL, alpha=0.25, lw=0, zorder=0)
ax.text(
    0.0007, max(full) * 1.08, 'full residual', color=S.SUB, fontsize=S.FS, ha='left', va='bottom'
)
for m in M:
    s = m['suff']
    mk = MK[m['name']]
    ax.plot(
        [s['off'][0]],
        [s['off'][1]],
        marker=mk,
        ms=S.MS,
        color='white',
        mec=S.CTRL,
        mew=0.7,
        ls='none',
        zorder=3,
    )
    ax.plot(
        [s['next'][0]],
        [s['next'][1]],
        marker=mk,
        ms=S.MS,
        color='#bdbdbd',
        mec=S.CTRL,
        mew=0.7,
        ls='none',
        zorder=3,
    )
    ax.plot(
        [s['random'][0]],
        [s['random'][1]],
        marker=mk,
        ms=S.MS,
        color=S.SUB,
        mec='white',
        mew=0.4,
        ls='none',
        zorder=3,
    )
    f = s['fitted']
    ax.plot([f[0], f[0]], [f[2], f[3]], color=S.IMG, lw=S.LW_CI, zorder=2)
    ax.plot(
        [f[0]],
        [f[1]],
        marker=mk,
        ms=S.MS + 0.6,
        color=S.IMG,
        mec='white',
        mew=0.4,
        ls='none',
        zorder=4,
    )
ax.set_xscale('log')
ax.set_yscale('symlog', linthresh=0.01, linscale=0.35)
ax.set_xlim(0.0005, 1.6)
ax.set_ylim(-0.006, 1.6)
ax.set_xticks([0.001, 0.01, 0.1, 1])
ax.set_xticklabels(['0.001', '0.01', '0.1', '1'])
ax.minorticks_off()
ax.set_yticks([0, 0.01, 0.1, 1])
ax.set_yticklabels(['0', '0.01', '0.1', '1'])
ax.yaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel('share of variance held')
ax.set_ylabel("share of the gray edit's effect recovered")
ax.text(0.42, 0.60, 'fitted 256-D', color=S.IMG, fontsize=S.FS, ha='right', va='center')
ax.text(0.15, 0.27, 'random in span', color=S.SUB, fontsize=S.FS, ha='right', va='center')
ax.text(0.011, 0.10, 'next 256', color=S.SUB, fontsize=S.FS, ha='center', va='bottom')
ax.text(
    0.02,
    0.0042,
    'outside\ntop 1,024',
    color=S.SUB,
    fontsize=S.FS,
    ha='left',
    va='center',
    linespacing=1.0,
)

S.letter(fig, 0.06, YTOP + 0.20, 'a')

# (b), (c) removal by dimension
PW, PG, X0 = 0.64, 0.07, 2.02
P256 = T['proj256']


def panel(j, m, site, y, ymax, yt, last_row):
    ax = S.ax_in(fig, X0 + j * (PW + PG), y, PW, ROW_H)
    d = m[site]
    ax.patch.set_alpha(0)
    for g in yt:
        ax.axhline(g, color=S.GRID, lw=0.4, zorder=0)
    ax.axhline(0, color=S.INK, lw=0.5, zorder=0)
    ax.fill_between(K, d['iw_lo'], d['iw_hi'], color=S.IMG, alpha=0.20, lw=0, zorder=1)
    ax.plot(K, d['rand'], color=S.CTRL, lw=S.LW_CTRL, zorder=2)
    ax.plot(K, d['pw'], color=S.PRIOR, lw=S.LW, marker='s', ms=2.4, mec='white', mew=0.4, zorder=3)
    ax.plot(K, d['iw'], color=S.IMG, lw=S.LW, marker='o', ms=2.6, mec='white', mew=0.4, zorder=4)
    if site == 'img':  # interval on prior-wins at 256 dimensions (supp tab:imgablate)
        lo, hi = P256[m['name']]['pw'][1:]
        ax.plot([256, 256], [lo, hi], color=S.PRIOR, lw=S.LW_CI, zorder=3)
    ax.set_xscale('log', base=2)
    ax.set_xlim(0.75, 2300)
    ax.set_ylim(-0.04 * ymax, ymax)
    ax.set_xticks([1, 16, 256])
    ax.set_xticklabels(['1', '16', '256'] if last_row else [])
    ax.minorticks_off()
    ax.set_yticks(yt)
    ax.set_yticklabels([str(v) for v in yt] if j == 0 else [])
    iw, pw = d['iw'][-1], d['pw'][-1]
    up = iw >= pw
    ax.text(
        340,
        iw,
        f'{iw:.1f}',
        color=S.IMG,
        fontsize=S.FS,
        ha='left',
        va='center_baseline' if abs(iw - pw) > 0.12 * ymax else ('bottom' if up else 'top'),
        clip_on=False,
        zorder=6,
    )
    ax.text(
        340,
        pw,
        f'{pw:.1f}',
        color=S.PRIOR,
        fontsize=S.FS,
        ha='left',
        va='center_baseline' if abs(iw - pw) > 0.12 * ymax else ('top' if up else 'bottom'),
        clip_on=False,
        zorder=6,
    )
    return ax


for j, m in enumerate(M):
    a1 = panel(j, m, 'img', Y0 + ROW_H + GAP, 50, [0, 20, 40], False)
    a1.set_title(m['name'], fontsize=S.FS_B, fontweight='bold', pad=3, x=0.56)
    a1.plot(
        [0.56 - {'LLaVA-NeXT': 0.60, 'LLaVA-1.5': 0.49, 'BakLLaVA': 0.47}[m['name']]],
        [1.075],
        marker=MK[m['name']],
        ms=S.MS,
        color='white',
        mec=S.INK,
        mew=0.8,
        ls='none',
        transform=a1.transAxes,
        clip_on=False,
    )
    a2 = panel(j, m, 'ans', Y0, 20, [0, 10, 20], True)
    if j == 0:
        a1.set_ylabel('image tokens\nreversed (%)', linespacing=1.05)
        a2.set_ylabel('answer position\nreversed (%)', linespacing=1.05)
    if j == 1:
        a2.set_xlabel('dimensions removed')
    if m['name'] == 'BakLLaVA':
        a1.annotate(
            '18 to 19%\nat $k$ = 2 to 4',
            xy=(2.9, 20.5),
            xytext=(0.9, 49),
            fontsize=S.FS,
            color=S.PRIOR,
            ha='left',
            va='top',
            linespacing=1.0,
            arrowprops=dict(arrowstyle='-', color=S.PRIOR, lw=0.5, shrinkA=0, shrinkB=1.5),
        )
S.letter(fig, X0 - 0.50, YTOP + 0.20, 'b')
S.letter(fig, X0 - 0.50, Y0 + ROW_H + 0.035, 'c')

# (d) other designs
G1 = [
    'InstructBLIP-7B',
    'LFM2-VL-3B',
    'Fuyu-8B',
    'Emu3',
    'Idefics2-8B',
    'Gemma-3-12B',
    'Qwen2.5-VL-7B',
]  # one model per design
G3 = [
    'LLaVA-1.5-7B',
    'BakLLaVA',
    'LLaVA-1.5-13B',
    'Qwen2.5-VL-7B',
]  # the LLaVA design through the same code
G2 = [
    'Gemma-3-4B',
    'Gemma-3-27B',
    'InstructBLIP-13B',
    'Idefics2-8B-chatty',
    'LFM2-VL-1.6B',
]  # other sizes and checkpoints
_have = [r['model'] for r in T['other']]
G2 += [m for m in _have if m not in G1 + G2 + G3]
ORDER = (
    [m for m in G1 if m in _have]
    + [None]
    + [m for m in G2 if m in _have]
    + [None]
    + [m for m in G3 if m in _have]
)
R = {r['model']: r for r in T['other']}
ys, y = {}, 0.0
for k in ORDER:
    if k is None:
        y += 0.45
        continue
    ys[k] = y
    y += 1.0
ymax = y - 1.0
DX_LAB, DX1, DW1, DX2, DW2 = 4.28, 5.14, 0.66, 5.92, 0.42
a1 = S.ax_in(fig, DX1, Y0, DW1, YTOP - Y0)
a2 = S.ax_in(fig, DX2, Y0, DW2, YTOP - Y0)
for a in (a1, a2):
    a.set_ylim(ymax + 0.6, -0.6)
    a.set_yticks([])
    a.spines['left'].set_visible(False)
    for i, k in enumerate([k for k in ORDER if k]):
        if i % 2 == 0:
            a.axhspan(ys[k] - 0.5, ys[k] + 0.5, color='#f4f4f4', lw=0, zorder=0)
for k, yy in ys.items():
    r = R[k]
    fails = r['reading'] != 'holds'
    a1.text(
        -0.07,
        yy,
        k,
        transform=a1.get_yaxis_transform(),
        fontsize=S.FS,
        ha='right',
        va='center',
        color=S.INK,
        clip_on=False,
    )
    a2.text(
        1.06,
        yy,
        r['reading'],
        transform=a2.get_yaxis_transform(),
        fontsize=S.FS,
        ha='left',
        va='center',
        color=S.INK if fails else S.SUB,
        clip_on=False,
    )
    iw, lo, hi = r['iw']
    pw, plo, phi = r['pw']
    a1.plot([plo, phi], [yy + 0.17, yy + 0.17], color=S.PRIOR, lw=S.LW_CI, zorder=2)
    a1.plot(
        [pw],
        [yy + 0.17],
        marker='s',
        ms=2.6,
        color=S.PRIOR,
        mec='white',
        mew=0.3,
        ls='none',
        zorder=3,
    )
    a1.plot(
        [r['rand']],
        [yy - 0.17],
        marker='D',
        ms=2.6,
        color='white',
        mec=S.CTRL,
        mew=0.7,
        ls='none',
        zorder=3,
    )
    a1.plot(
        [r['vm']],
        [yy - 0.17],
        marker='^',
        ms=2.6,
        color='white',
        mec=S.CTRL,
        mew=0.7,
        ls='none',
        zorder=3,
    )
    a1.plot([lo, hi], [yy - 0.17, yy - 0.17], color=S.IMG, lw=S.LW_CI, zorder=4)
    a1.plot(
        [iw],
        [yy - 0.17],
        marker='o',
        ms=3.0,
        color=S.IMG,
        mec='white',
        mew=0.3,
        ls='none',
        zorder=5,
    )
    sh, slo, shi = r['share']
    ok = slo >= 0.5
    a2.plot([slo, shi], [yy, yy], color=S.IMG, lw=S.LW_CI, zorder=2)
    a2.plot(
        [sh],
        [yy],
        marker='o',
        ms=3.0,
        color=S.IMG if ok else 'white',
        mec='white' if ok else S.IMG,
        mew=0.3 if ok else 0.8,
        ls='none',
        zorder=3,
    )
a1.set_xlim(-3, 72)
a1.set_xticks([0, 30, 60])
fig.text(
    (DX1 + DW1 / 2) / W,
    (YTOP + 0.03) / H,
    'reversed by\nremoval (%)',
    fontsize=S.FS,
    color=S.SUB,
    va='baseline',
    ha='center',
    linespacing=1.0,
)
a2.set_xlim(0, 1.05)
a2.set_xticks([0, 0.5, 1])
a2.set_xticklabels(['0', '0.5', '1'])
a2.axvline(0.5, color=S.INK, lw=0.5, ls=(0, (2, 2)), zorder=1)
fig.text(
    (DX2 + DW2 / 2) / W,
    (YTOP + 0.03) / H,
    'share of full\nablation',
    fontsize=S.FS,
    color=S.SUB,
    va='baseline',
    ha='center',
    linespacing=1.0,
)
S.letter(fig, DX_LAB + 0.02, YTOP + 0.20, 'd')
fig.text(
    (DX2 + DW2 + 0.05) / W,
    (YTOP + 0.03) / H,
    'reading',
    fontsize=S.FS,
    color=S.SUB,
    va='baseline',
    ha='left',
)

# legend (one line across the top)
hs = [
    Line2D([], [], color=S.IMG, lw=S.LW, marker='o', ms=2.8, mec='white', mew=0.4),
    Line2D([], [], color=S.PRIOR, lw=S.LW, marker='s', ms=2.6, mec='white', mew=0.4),
    Line2D(
        [], [], color=S.CTRL, lw=S.LW_CTRL, marker='D', ms=2.6, mfc='white', mec=S.CTRL, mew=0.7
    ),
    Line2D([], [], color='none', marker='^', ms=2.6, mfc='white', mec=S.CTRL, mew=0.7),
]
fig.legend(
    hs,
    ['image-wins reversed', 'prior-wins reversed', 'random subspace', 'off-block'],
    loc='upper left',
    bbox_to_anchor=((X0 - 0.52) / W, 1.0),
    ncol=4,
    handlelength=1.5,
    handletextpad=0.4,
    columnspacing=1.1,
    borderaxespad=0.2,
)
S.save(fig, out)
