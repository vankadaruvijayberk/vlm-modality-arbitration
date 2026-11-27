"""Supp. Fig. 4: correlation between the shift of the answer-concept projection and the shift of the margin, per lever and model.
Values are the twelve bars of panel (a) of the earlier four-panel figure (fig5_coordinate.pdf), read from its vector marks
(bar tops on the 0 to 1 axis). Usage: python3 fig_supp_levers.py out"""

import sys
import figstyle as S

S.use()
import matplotlib.pyplot as plt

OUT = sys.argv[1]
M = ['LLaVA-NeXT', 'LLaVA-1.5', 'BakLLaVA']
COL = ['#0072B2', '#E69F00', '#009E73']
MK = ['o', 's', 'D']
LEV = ['pixel edits', 'object size', 'attention steering', 'concept injection*']
R = {
    'LLaVA-NeXT': [0.81, 0.74, 0.70, 0.68],
    'LLaVA-1.5': [0.84, 0.79, 0.71, 0.59],
    'BakLLaVA': [0.70, 0.58, 0.56, 0.41],
}
W, H = 3.6, 1.75
fig = plt.figure(figsize=(W, H))
ax = S.ax_in(fig, 1.12, 0.62, W - 1.12 - 0.12, H - 0.62 - 0.08)
for j, lev in enumerate(LEV):
    y = len(LEV) - 1 - j
    if j % 2 == 0:
        ax.axhspan(y - 0.5, y + 0.5, color='#f3f3f3', lw=0, zorder=0)
    for i, m in enumerate(M):
        ax.plot(
            [R[m][j]],
            [y + (1 - i) * 0.22],
            marker=MK[i],
            ms=4.2,
            color=COL[i],
            mec='white',
            mew=0.4,
            ls='none',
            zorder=3,
            label=m if j == 0 else None,
        )
ax.set_ylim(-0.5, len(LEV) - 0.5)
ax.set_yticks(range(len(LEV)))
ax.set_yticklabels(LEV[::-1])
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
ax.set_xlabel('correlation of projection shift with margin shift', labelpad=2)
ax.grid(axis='x', color=S.GRID, lw=0.5)
ax.set_axisbelow(True)
fig.legend(
    loc='lower center',
    ncol=3,
    bbox_to_anchor=(0.5, -0.01),
    handletextpad=0.2,
    columnspacing=1.0,
    borderaxespad=0.1,
)
S.save(fig, OUT)
