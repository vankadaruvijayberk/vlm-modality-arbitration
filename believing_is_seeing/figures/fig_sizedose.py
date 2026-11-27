"""Fig. 3, object-size dose. One column (3.25 in). Loads figdata_main.json (built by experiments/cpu/FD2_figdata.py from the per-item outputs:
sizedose_v1_<model>.parquet and P2_qwen_edits.parquet); nothing is typed in by hand.
Small multiples, one model per panel: mean paired margin shift against the original image with a bootstrap 95% interval,
over the middle half (25 to 75%) and the middle 80% (10 to 90%) of the per-item shifts.
Usage: python3 fig_sizedose.py figdata_main.json out [figdata_extra.json]"""

import json, sys
import figstyle as S

S.use()
import matplotlib.pyplot as plt

D = json.load(open(sys.argv[1]))
out = sys.argv[2]
sd, qw = D['sizedose'], D.get('qwen_edits')
if len(sys.argv) > 3:
    qw = json.load(open(sys.argv[3]))['qwen_edits']  # figdata_extra.json holds the per-item quantiles
MODELS = [('LLaVA-NeXT', 'nextm7b'), ('LLaVA-1.5', 'llava15'), ('BakLLaVA', 'bakllava')]
panels = []
for name, tag in MODELS:
    r = sd[tag]
    rows = sorted(r['rows'], key=lambda x: x['scale'])
    panels.append(
        dict(
            name=name,
            n=r['n'],
            x=[v['scale'] for v in rows],
            m=[v['mean'] for v in rows],
            lo=[v['ci'][0] for v in rows],
            hi=[v['ci'][1] for v in rows],
            q=[v['q'] for v in rows],
        )
    )
if qw:
    xs, m, lo, hi, q, n = [], [], [], [], [], None
    for a, v in sorted(qw.get('rows', qw).items()):
        if a.startswith('size_') and 'mean' in v:
            xs.append(float(a.split('_')[1]))
            m.append(v['mean'])
            lo.append(v['ci'][0])
            hi.append(v['ci'][1])
            q.append(v.get('q'))
            n = v.get('n_pair', v.get('n'))
    panels.append(dict(name='Qwen2.5-VL', n=n, x=xs, m=m, lo=lo, hi=hi, q=q))

W, H = S.COL_W, 1.88
fig = plt.figure(figsize=(W, H))
X0, PW, GAP, Y0, PH = 0.43, 0.655, 0.05, 0.36, 0.98
YL = (-2.15, 0.85)
for i, p in enumerate(panels):
    ax = S.ax_in(fig, X0 + i * (PW + GAP), Y0, PW, PH)
    ax.axvspan(1.0, 1.62, color='#f1f1f1', lw=0, zorder=0)
    ax.axhline(0, color=S.INK, lw=0.6, zorder=1)
    if all(v is not None for v in p['q']):
        ax.fill_between(
            p['x'],
            [v[1] for v in p['q']],
            [v[3] for v in p['q']],
            color=S.IMG,
            alpha=0.16,
            lw=0,
            zorder=2,
        )
        ax.plot(p['x'], [v[2] for v in p['q']], color=S.IMG, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
    ax.plot(p['x'], p['m'], color=S.IMG, lw=S.LW, zorder=4)
    for x, m, lo, hi in zip(p['x'], p['m'], p['lo'], p['hi']):
        ax.plot([x, x], [lo, hi], color=S.IMG, lw=S.LW_CI + 0.3, zorder=4, solid_capstyle='butt')
        excl = hi < 0 or lo > 0
        ax.plot([x], [m], 'o', ms=3.4, mfc=S.IMG if excl else 'white', mec=S.IMG, mew=0.8, zorder=5)
    # value labels at the two shrink arms
    ax.annotate(
        f"{p['m'][0]:+.2f}".replace('-', S.MINUS),
        (p['x'][0], p['lo'][0]),
        xytext=(-3, -6.5),
        textcoords='offset points',
        fontsize=S.FS,
        color=S.IMG,
        ha='left',
        va='center',
        zorder=6,
    )
    ax.set_xlim(0.38, 1.62)
    ax.set_ylim(*YL)
    ax.set_xticks([0.5, 1.0, 1.5])
    ax.set_xticklabels(['0.5', '1', '1.5'])
    ax.set_xticks([0.75, 1.25], minor=True)
    ax.tick_params(which='minor', length=1.5, width=0.5)
    ax.set_yticks([-2, -1.5, -1, -0.5, 0, 0.5])
    ax.set_yticklabels([S.MINUS + '2', '', S.MINUS + '1', '', '0', ''] if i == 0 else [])
    ax.grid(axis='y', color=S.GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(p['name'], fontsize=S.FS_B, fontweight='bold', pad=11)
    ax.text(
        0.5,
        1.035,
        f"n = {p['n']}",
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        fontsize=S.FS,
        color=S.SUB,
    )
    if max(p['x']) < 1.2:
        ax.text(
            1.31,
            YL[0] + 0.2,
            'not run',
            fontsize=S.FS,
            color=S.MUTE,
            ha='center',
            va='bottom',
            rotation=90,
        )
    if i == 0:
        ax.set_ylabel('margin shift (logits)')
fig.text(
    (X0 + (len(panels) * (PW + GAP) - GAP) / 2) / W,
    0.035 / H,
    'object size (× original; 1 = recomposited at the original size)',
    ha='center',
    va='bottom',
    fontsize=S.FS,
)
# legend row above the titles
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

yl = (H - 0.085) / H
x = 0.07
r = fig.canvas.get_renderer()


def put(x, draw, label):
    draw(x)
    t = fig.text((x + 0.22) / W, yl, label, va='center', ha='left', fontsize=S.FS, color=S.SUB)
    return x + 0.22 + t.get_window_extent(r).width / fig.dpi + 0.11


x = put(
    x,
    lambda x: (
        fig.add_artist(Line2D([x / W, (x + 0.18) / W], [yl, yl], color=S.IMG, lw=S.LW)),
        fig.add_artist(
            Line2D([(x + 0.09) / W], [yl], color=S.IMG, marker='o', ms=3.2, mew=0.8, ls='none')
        ),
    ),
    'mean, 95% CI',
)
x = put(
    x,
    lambda x: fig.add_artist(
        Line2D([x / W, (x + 0.18) / W], [yl, yl], color=S.IMG, lw=0.7, ls=(0, (2, 1.5)))
    ),
    'median',
)
x = put(
    x,
    lambda x: fig.add_artist(
        Rectangle(
            (x / W, yl - 0.035 / H),
            0.18 / W,
            0.07 / H,
            color=S.IMG,
            alpha=0.16,
            lw=0,
            transform=fig.transFigure,
        )
    ),
    'middle half',
)
x = put(
    x,
    lambda x: fig.add_artist(
        Rectangle(
            (x / W, yl - 0.035 / H),
            0.18 / W,
            0.07 / H,
            color='#e4e4e4',
            lw=0,
            transform=fig.transFigure,
        )
    ),
    'enlarged',
)
assert x - 0.11 <= W, x
S.save(fig, out)
