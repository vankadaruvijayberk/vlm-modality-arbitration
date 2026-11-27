"""Supplement figure: object-only against rest-only edits on the three LLaVA models (WHOOPS conflicts with a mask).
Values are from report_FD4_objrest.txt (localized pass) and the matched-region reruns. Usage: python3 fig_objrest_llava.py out
"""

import sys
import figstyle as S

S.use()
import matplotlib.pyplot as plt

OUT = sys.argv[1]
M = ['LLaVA-NeXT', 'LLaVA-1.5', 'BakLLaVA']
D = {
    'gray': {
        'obj': [(-0.834, -1.061, -0.631), (-0.470, -0.644, -0.316), (-0.642, -0.887, -0.426)],
        'rest': [(-0.278, -0.419, -0.133), (-0.091, -0.220, 0.030), (-0.338, -0.515, -0.158)],
    },
    'blur 8': {
        'obj': [(-0.975, -1.170, -0.789), (-0.588, -0.762, -0.435), (-0.811, -1.035, -0.590)],
        'rest': [(-0.440, -0.590, -0.284), (0.034, -0.090, 0.169), (-0.123, -0.307, 0.069)],
    },
    'noise 60': {
        'obj': [(-0.485, -0.602, -0.370), (-0.256, -0.368, -0.152), (-0.399, -0.560, -0.239)],
        'rest': [(-0.187, -0.297, -0.081), (0.046, -0.044, 0.131), (-0.099, -0.256, 0.062)],
    },
}
NEXT = (-0.209, -0.287, -0.137)  # report_P1r_matchedregion_nextm7b.txt
ELSE = [
    NEXT,
    (-0.104, -0.177, -0.033),
    (-0.178, -0.279, -0.077),
]  # region elsewhere under gray: LLaVA-NeXT, LLaVA-1.5, BakLLaVA (matched-region reruns)
W, H = 6.5, 1.85
fig = plt.figure(figsize=(W, H))
x0, gap = 0.95, 0.22
pw = (W - x0 - 0.1 - 2 * gap) / 3
for k, (name, d) in enumerate(D.items()):
    ax = S.ax_in(fig, x0 + k * (pw + gap), 0.68, pw, H - 0.68 - 0.24)
    ax.axvline(0, color=S.INK, lw=0.6, zorder=1)
    for i, m in enumerate(M):
        y = len(M) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color='#f3f3f3', lw=0, zorder=0)
        for key, col, mk, dy in (('obj', S.IMG, 'o', 0.2), ('rest', S.CTRL, 's', -0.02)):
            v, lo, hi = d[key][i]
            ax.plot([lo, hi], [y + dy] * 2, color=col, lw=1.0, zorder=2)
            ax.plot(
                [v],
                [y + dy],
                marker=mk,
                ms=3.6,
                color=col,
                mec='white',
                mew=0.4,
                ls='none',
                zorder=3,
            )
        if name == 'gray' and ELSE[i] is not None:
            v, lo, hi = ELSE[i]
            ax.plot([lo, hi], [y - 0.26] * 2, color=S.CTRL, lw=1.0, zorder=2)
            ax.plot(
                [v],
                [y - 0.26],
                marker='D',
                ms=3.2,
                color='white',
                mec=S.CTRL,
                mew=0.8,
                ls='none',
                zorder=3,
            )
    ax.set_ylim(-0.5, len(M) - 0.5)
    ax.set_xlim(-1.3, 0.3)
    ax.set_xticks([-1, -0.5, 0])
    ax.set_xticklabels([S.MINUS + '1', S.MINUS + '0.5', '0'])
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(M[::-1] if k == 0 else [])
    ax.tick_params(axis='y', length=0)
    ax.set_title(name, fontsize=S.FS_B, fontweight='bold', pad=3)
    ax.set_xlabel('margin shift against the clean image (logits)' if k == 1 else '')
handles = [
    plt.Line2D([], [], color=S.IMG, marker='o', ms=3.6, lw=1.0, mec='white', mew=0.4),
    plt.Line2D([], [], color=S.CTRL, marker='s', ms=3.6, lw=1.0, mec='white', mew=0.4),
    plt.Line2D([], [], color=S.CTRL, marker='D', ms=3.2, lw=1.0, mfc='white', mec=S.CTRL, mew=0.8),
]
fig.legend(
    handles,
    ['object only', 'rest only', 'region of the object\'s area elsewhere (gray only)'],
    loc='lower left',
    bbox_to_anchor=(x0 / W, -0.03),
    ncol=3,
    fontsize=S.FS,
    frameon=False,
    handlelength=1.6,
    columnspacing=1.4,
)
S.letter(fig, 0.05, H - 0.14, 'a')
S.save(fig, OUT)
