"""Fig. 2 (two cues) and Fig. 4 (the pathway by depth), all eleven models.
Reads figdata_main.json and figdata_extra.json (written by experiments/cpu/FD2_figdata.py and FD3_figdata.py from
the per-model result files): band maps with the crossing-depth bootstrap, readout by depth, rule fits on both
dose grids, object edits with paired differences, dose curves with cluster-bootstrap intervals. Cells that exist
only in the per-model analyses or the API runs (marked with a dagger in Table 1) are parsed from the paper's
tables in data/paper_tables.tex, never typed here.
Usage: FIGMODE=cues|path python3 fig_cues_path.py figdata_main.json paper_tables.tex paper_tables.tex out [figdata_extra.json]"""

import json, re, sys, numpy as np
import figstyle as S

S.use()
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = json.load(open(sys.argv[1]))
main = open(sys.argv[2]).read().split('\n')
supp = open(sys.argv[3]).read().split('\n')
OUT = sys.argv[4]
X = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
import os
from matplotlib.transforms import Bbox

MODE = os.environ.get(
    'FIGMODE', 'all'
)  # 'path': band maps and readout only; 'cues': weights, object edits and dose only
YCUT = 2.52
LET = (
    {'c': 'a', 'd': 'b', 'e': 'c', 'f': 'd', 'g': 'e'}
    if MODE == 'cues'
    else {k: k for k in 'bcdefg'}
)


class NullAx:
    def plot(self, *a, **k):
        pass

    def text(self, *a, **k):
        pass

    def get_xlim(self):
        return (0, 1)

    def get_yaxis_transform(self):
        return None


# name, tag in the shared notebook, fit at the input size, fit on the full-size image, design line, Table 1 row key
M = [
    ('LLaVA-NeXT', None, None, None, 'CLIP + MLP', 'LLaVA-NeXT'),
    ('LLaVA-1.5', 'llava15_x', 'llava15_x_d336', 'llava15_x', 'CLIP + MLP', 'LLaVA-1.5'),
    ('BakLLaVA', 'bakllava_x', 'bakllava_x_d336', 'bakllava_x', 'CLIP + MLP', 'BakLLaVA'),
    ('Qwen2.5-VL', 'qwen25vl7b_x', None, None, 'ViT + MLP', 'Qwen2.5-VL'),
    (
        'InstructBLIP',
        'instructblip7b',
        'instructblip7b_d224',
        'instructblip7b',
        'Q-Former',
        'InstructBLIP',
    ),
    ('Idefics2', 'idefics2_8b', 'idefics2_8b', None, 'perceiver', 'Idefics2'),
    ('LFM2-VL', 'lfm2vl3b', 'lfm2vl3b', None, 'conv-attn LM', 'LFM2-VL'),
    ('Fuyu', 'fuyu8b', 'fuyu8b', None, 'no encoder', 'Fuyu'),
    ('Emu3', 'emu3chat', 'emu3chat_a262144', 'emu3chat', 'VQ tokens', 'Emu3'),
    ('Llama-3.2', 'llama32v11b', 'llama32v11b_d560', 'llama32v11b', 'cross-attention', 'Llama-3.2'),
    ('Gemma-3', 'gemma3_12b', 'gemma3_12b', None, 'pooled tokens', 'Gemma-3'),
]


def clean(s):
    return re.sub(
        r'\\[a-zA-Z]+',
        '',
        s.replace('$', '')
        .replace('\\%', '%')
        .replace('\\\\', '')
        .replace('^', '')
        .replace('{', '')
        .replace('}', ''),
    ).strip()


def table(lines, label):
    i = next(k for k, l in enumerate(lines) if '\\label{' + label + '}' in l)
    rows = []
    for l in lines[i + 1 :]:
        if '&' in l:
            rows.append([clean(c) for c in l.split('&')])
        if '\\end{tabular}' in l:
            break
    return rows


def vci(s):
    m = re.match(
        r'\s*([+\-−]?[\d.]+)\s*(?:\[\s*([+\-−]?[\d.]+),\s*([+\-−]?[\d.]+)\])?', s.replace('−', '-')
    )
    return [float(x) if x is not None else None for x in m.groups()] if m else None


T1 = {r[0]: r for r in table(main, 'tab:models')[1:]}


def t1(key):
    return next(r for k, r in T1.items() if k.startswith(key))


API = [(r[0], vci(r[6]), vci(r[7])) for r in table(supp, 'tab:frontier')[1:]]

rows = []
for name, tag, fin, ffull, design, key in M:
    r = dict(name=name, tag=tag, design=design)
    tr = t1(key)
    b = D['band'].get(tag) if tag else None
    if b:
        c, a = b['cond']['conflict'], b['cond'].get('agree')
        r['cross'] = [c['crossing']] + c['crossing_boot']['ci']
        r['band'] = b
        r['n_band'] = c['n']
        if a and a.get('crossing') is not None:
            r['cross_agree'] = [a['crossing']] + (a['crossing_boot']['ci'] or [None, None])
            r['n_agree'] = a['n']
    else:
        r['cross'] = [float(re.match(r'[\d.]+', tr[6]).group()), None, None]
    f = D['fit'].get(fin) if fin else None
    if f:
        r['a'] = [f['a']] + f['a_ci']
        r['b'] = [f['b']] + f['b_ci']
    else:
        r['a'], r['b'] = vci(tr[4]), vci(tr[5])
        r['rule_from_table'] = True
    if ffull and ffull != fin:
        g = D['fit'][ffull]
        r['a_full'] = [g['a']] + g['a_ci']
        r['dose'] = (D['dose'][fin], D['dose'][ffull])
    OBJ_TAG = {
        'LLaVA-NeXT': 'nextm7b_x'
    }  # common-protocol object edits for a model whose band map is not drawn in panel a
    p = D['objrest_pairs'].get(tag or OBJ_TAG.get(name))
    LT = {'LLaVA-NeXT': 'localized_v1_nextm7b', 'BakLLaVA': 'localized_v1_bakllava'}.get(name)
    if p:
        r['obj'] = p
    elif LT and LT in X.get('localized', {}):
        L = X['localized'][LT]
        c, pr = L['cells'], L['pairs']
        o = {}
        for e, k in (('gray', 'saturation|0'), ('blur', 'blur|8'), ('noise', 'noise|60')):
            o[e] = dict(
                object=c[k + '|inside']['mean'],
                object_ci=c[k + '|inside']['ci'],
                rest=c[k + '|outside']['mean'],
                rest_ci=c[k + '|outside']['ci'],
                diff=pr[k]['mean'],
                diff_ci=pr[k]['ci'],
            )
        r['obj'] = o
        r['obj_per_model'] = True
    if tag and tag in D['readout']:
        r['readout'] = D['readout'][tag]
    rows.append(r)
rows.sort(key=lambda r: (round(r['cross'][0], 3), r['name']))
names = [r['name'] for r in rows] + [a[0] for a in API]
NR = len(names)

W, H = S.FULL_W, 4.74
fig = plt.figure(figsize=(W, H))
txt = lambda x, y, s, **k: fig.text(x / W, y / H, s, **k)

# (a) band maps, with the readout by depth under each
B = [r for r in rows if 'band' in r] if MODE != 'cues' else []
nb = max(len(B), 1)
x0, gap = 0.50, 0.055
pw = (W - x0 - 0.05 - (nb - 1) * gap) / nb
y_ro, h_ro, y_bd, h_bd = 2.86, 0.34, 3.26, 0.78
for k, r in enumerate(B):
    b = r['band']
    nl = b['n_layers']
    x = np.array([bb[0] / nl for bb in b['bands']])
    c = b['cond']['conflict']
    xl = (-0.04, 1.0)
    ax = S.ax_in(fig, x0 + k * (pw + gap), y_bd, pw, h_bd)
    for y in (0, 0.5, 1):
        ax.axhline(y, color=S.GRID, lw=0.5, zorder=0)
    cr = r['cross']
    ax.axvline(cr[0], color=S.SUB, lw=0.6, zorder=1)
    ax.plot(
        cr[1:], [1.13, 1.13], color=S.INK, lw=1.6, solid_capstyle='butt', zorder=5, clip_on=False
    )
    for key, col, mk in (('image', S.IMG, 'o'), ('answer', S.INK, 's')):
        lo, hi = np.array(c[key + '_ci']).T
        ax.fill_between(x, lo, hi, color=col, alpha=0.20, lw=0, zorder=2)
        ax.plot(
            x,
            c[key],
            color=col,
            lw=S.LW,
            marker=mk,
            ms=2.6,
            mec='white',
            mew=0.4,
            zorder=3,
            clip_on=False,
        )
    ag = b['cond'].get('agree')
    if ag:
        for key, col in (('image', S.IMG), ('answer', S.INK)):
            ax.plot(x, ag[key], color=col, lw=0.7, ls=(0, (1.5, 1.2)), zorder=4)
    ax.set_xlim(*xl)
    ax.set_ylim(-0.08, 1.16)
    ax.set_xticks([0, 0.5])
    ax.set_xticklabels([])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(['0', '0.5', '1'] if k == 0 else [])
    if k:
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    ax.text(
        0.5,
        1.40,
        r['name'],
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        fontweight='bold',
        fontsize=S.FS_B,
    )
    ax.text(
        0.5,
        1.235,
        r['design'],
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        color=S.SUB,
        fontsize=S.FS,
    )
    ax.text(
        0.5,
        1.07,
        f"{cr[0]:.2f} · n = {r['n_band']}",
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        fontsize=S.FS,
    )
    # readout by depth: AUROC of the untrained margin for the decision, layer L at depth L / number of layers
    ro = r.get('readout')
    a2 = S.ax_in(fig, x0 + k * (pw + gap), y_ro, pw, h_ro)
    for y in (0.5, 0.75, 1.0):
        a2.axhline(y, color=S.GRID if y > 0.5 else S.MUTE, lw=0.5, zorder=0)
    a2.axvline(cr[0], color=S.SUB, lw=0.6, zorder=1)
    if ro:
        auc = np.array(ro['whoops_aha']['auc'], float)
        d = (np.arange(len(auc)) + 1) / ro['n_layers']
        a2.plot(d, auc, color=S.INK, lw=1.0, zorder=3)
    a2.set_xlim(*xl)
    a2.set_ylim(0.40, 1.03)
    a2.set_xticks([0, 0.5])
    a2.set_xticklabels(['0', '0.5'])
    a2.set_yticks([0.5, 1.0])
    a2.set_yticklabels(['0.5', '1'] if k == 0 else [])
    if k:
        a2.spines['left'].set_visible(False)
        a2.tick_params(axis='y', length=0)
if MODE != 'cues':
    txt(
        x0 - 0.36,
        y_bd + h_bd / 2,
        "share of the gray\nedit's effect",
        rotation=90,
        ha='center',
        va='center',
        linespacing=1.0,
        fontsize=S.FS,
    )
    txt(
        x0 - 0.36,
        y_ro + h_ro / 2,
        'readout\nAUROC',
        rotation=90,
        ha='center',
        va='center',
        linespacing=1.0,
        fontsize=S.FS,
    )
    txt(
        x0 + (nb * (pw + gap) - gap) / 2,
        y_ro - 0.255,
        'relative depth (band maps: first layer of the patched band / number of layers; readout: layer / number of layers)',
        ha='center',
        va='center',
        fontsize=S.FS,
    )
    if MODE != 'path':
        S.letter(fig, 0.02, H - 0.13, 'a')
    yl = H - 0.095
    xx = 0.26

    def leg(xx, label, **kw):
        fig.add_artist(Line2D([xx / W, (xx + 0.2) / W], [yl / H] * 2, **kw))
        t = txt(xx + 0.24, yl, label, va='center', fontsize=S.FS, color=S.SUB)
        return xx + 0.24 + t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.13

    xx = leg(
        xx,
        'gray copy patched at the image positions',
        color=S.IMG,
        lw=S.LW,
        marker='o',
        ms=2.6,
        mec='white',
        mew=0.4,
    )
    xx = leg(
        xx, 'at the answer position', color=S.INK, lw=S.LW, marker='s', ms=2.6, mec='white', mew=0.4
    )
    xx = leg(xx, 'prior-agreeing items', color=S.INK, lw=0.7, ls=(0, (1.5, 1.2)))
    xx = leg(xx, 'crossing depth (bar: 95% CI)', color=S.SUB, lw=0.6)
    assert xx - 0.13 <= W - 0.03, xx
if MODE == 'path':
    bb = Bbox([[0, YCUT], [W, H]])
    fig.savefig(OUT + '.pdf', bbox_inches=bb)
    fig.savefig(OUT + '.png', dpi=300, bbox_inches=bb)
    print('wrote', OUT + '.pdf')
    sys.exit(0)

# rows shared by (b) to (f)
yb, rh = 0.50, 0.128
hb = NR * rh
Y = {m: NR - 1 - i for i, m in enumerate(names)}
n_api = len(API)
XL = 0.98
for m in names:
    txt(XL - 0.03, yb + (Y[m] + 0.6) * rh, m, ha='right', va='center', fontsize=S.FS)


def col(x, w, lo, hi, ticks, xlabel, head, lt, zero=True, fmt='%g'):
    ax = S.ax_in(fig, x, yb, w, hb)
    ax.set_ylim(-0.6, NR - 0.4)
    ax.set_xlim(lo, hi)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    for i in range(NR):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color='#f4f4f4', lw=0, zorder=0)
    ax.axhline(n_api - 0.5, color=S.MUTE, lw=0.5)
    if zero:
        ax.axvline(0, color=S.INK, lw=0.6, zorder=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([(fmt % t).replace('-', S.MINUS) for t in ticks])
    ax.set_xlabel(xlabel, labelpad=2, linespacing=1.0)
    S.letter(fig, x - 0.02, yb + hb + 0.07, lt)
    txt(x + 0.11, yb + hb + 0.07, head, ha='left', va='baseline', fontweight='bold', fontsize=S.FS)
    return ax


def mark(ax, y, v, lo, hi, color, mk='o', fill=True, ms=3.3, z=3):
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=color, lw=S.LW_CI, solid_capstyle='butt', zorder=z)
    ax.plot(
        [v],
        [y],
        marker=mk,
        ms=ms,
        color=color if fill else 'white',
        mec=color,
        mew=0.7,
        ls='none',
        zorder=z + 1,
    )


def dash(ax, y):
    ax.text(
        0.5,
        y,
        '–',
        transform=ax.get_yaxis_transform(),
        ha='center',
        va='center',
        color=S.CTRL,
        fontsize=S.FS,
    )


axc = (
    col(XL + 0.06, 0.54, 0.40, 0.86, [0.5, 0.7], 'crossing depth', 'crossing', 'b', zero=False)
    if MODE != 'cues'
    else NullAx()
)
CU = MODE == 'cues'
axa = col(
    XL + (0.06 if CU else 0.72),
    0.80 if CU else 0.64,
    -0.12,
    0.47,
    [0, 0.2, 0.4],
    'per unit of\nlog precision',
    'precision $a$',
    LET['c'],
)
axb = col(
    XL + (0.96 if CU else 1.46),
    0.80 if CU else 0.64,
    -0.12,
    0.47,
    [0, 0.2, 0.4],
    'per nat of prior',
    'prior $b$',
    LET['d'],
)
axo = col(
    XL + (1.88 if CU else 2.22),
    1.02,
    -1.62,
    0.32,
    [-1.5, -1, -0.5, 0],
    'shift under gray (logits)',
    'the object',
    LET['e'],
)
axd = col(
    XL + (3.04 if CU else 3.38),
    1.02,
    -2.05,
    0.32,
    [-2, -1.5, -1, -0.5, 0],
    'object − rest (logits)',
    'object − rest',
    LET['f'],
)


def key(ax, items, x0=0.10):
    # marker key in the rows of the API models, which have no measurement in this column
    for i, (mk, col_, fill, label) in enumerate(items):
        y = n_api - 1 - i
        xa = ax.get_xlim()[0] + x0 * (ax.get_xlim()[1] - ax.get_xlim()[0])
        ax.plot(
            [xa],
            [y],
            marker=mk,
            ms=3.0,
            color=col_ if fill else 'white',
            mec=col_,
            mew=0.7,
            ls='none',
            zorder=4,
        )
        ax.text(
            x0 + 0.09,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha='left',
            va='center',
            color=S.SUB,
            fontsize=S.FS,
        )


key(axc, [('o', S.INK, True, 'conflict'), ('o', S.INK, False, 'agree')], 0.12)
key(
    axo,
    [('o', S.IMG, True, 'object'), ('s', S.CTRL, True, 'rest'), ('D', S.CTRL, False, 'elsewhere')],
)
key(axd, [('o', S.INK, True, 'gray'), ('^', S.INK, True, 'blur'), ('v', S.INK, True, 'noise')])
for r in rows:
    y = Y[r['name']]
    cr = r['cross']
    if cr[1] is not None:
        mark(axc, y + 0.2, *cr, S.INK, 'o', True, 3.0)
        if 'cross_agree' in r:
            mark(axc, y - 0.2, *r['cross_agree'], S.INK, 'o', False, 3.0)
    else:
        mark(axc, y, cr[0], None, None, S.INK, 'D', True, 2.8)
    a = r['a']
    if 'a_full' in r:
        v, lo, hi = r['a_full']
        mark(axa, y - 0.24, v, lo, hi, S.CTRL, 'o', False, 2.6, 2)
        axa.annotate(
            '',
            xy=(a[0] - 0.03, y + 0.10),
            xytext=(v + 0.025, y - 0.20),
            arrowprops=dict(arrowstyle='->', lw=0.5, color=S.CTRL, shrinkA=0, shrinkB=0),
        )
    mark(axa, y + (0.10 if 'a_full' in r else 0), *a, S.IMG, 'o', a[1] > 0)
    mark(axb, y, *r['b'], S.PRIOR, 's', r['b'][1] > 0)
    o = r.get('obj')
    if o:
        g = o['gray']
        mark(axo, y + 0.27, g['object'], *g['object_ci'], S.IMG, 'o', True, 3.0)
        mark(axo, y, g['rest'], *g['rest_ci'], S.CTRL, 's', True, 2.8)
        if 'gray_random' in o:
            mark(
                axo,
                y - 0.27,
                o['gray_random']['mean'],
                *o['gray_random']['ci'],
                S.CTRL,
                'D',
                False,
                2.6,
            )
        for e, dy, mk in (('gray', 0.27, 'o'), ('blur', 0.0, '^'), ('noise', -0.27, 'v')):
            if e in o:
                mark(
                    axd,
                    y + dy,
                    o[e]['diff'],
                    *o[e]['diff_ci'],
                    S.INK,
                    mk,
                    o[e]['diff_ci'][1] < 0,
                    2.8,
                )
    else:
        dash(axo, y)
        dash(axd, y)
for nm, a, b in API:
    y = Y[nm]
    mark(axa, y, *a, S.IMG, 'D', a[1] > 0, 3.0)
    mark(axb, y, *b, S.PRIOR, 'D', b[1] > 0, 3.0)

# (g) dose on the full-size image against the input size
two = [r for r in rows if 'dose' in r]
xd = XL + (4.56 if CU else 4.90)
wd = W - xd - 0.06
for j, (fam, lab, xt) in enumerate(
    (('blur', 'blur radius (px)', [0, 2, 4, 6, 8]), ('noise', 'noise σ', [0, 20, 40, 60]))
):
    ax = S.ax_in(fig, xd, yb + (1 - j) * (hb / 2 + 0.13), wd, hb / 2 - 0.19)
    for y in (-0.4, -0.2, 0):
        ax.axhline(y, color=S.GRID if y else S.INK, lw=0.5 if y else 0.6, zorder=0)
    for r in two:
        for dd, col_, lw, z, band in (
            (r['dose'][1], S.CTRL, S.LW_CTRL, 2, False),
            (r['dose'][0], S.IMG, 1.0, 3, True),
        ):
            f = dd['fam'][fam]
            xs = [0] + f['levels']
            ys = [0] + f['delta']
            if band:
                ax.fill_between(
                    xs,
                    [0] + f['delta_lo'],
                    [0] + f['delta_hi'],
                    color=col_,
                    alpha=0.10,
                    lw=0,
                    zorder=1,
                )
            ax.plot(
                xs,
                ys,
                color=col_,
                lw=lw,
                marker='o',
                ms=1.7,
                mec='none',
                zorder=z,
                clip_on=False,
                ls='-' if band else (0, (3, 1.5)),
            )
    ax.set_ylim(-0.50, 0.06)
    ax.set_yticks([-0.4, -0.2, 0])
    ax.set_yticklabels([S.MINUS + '0.4', S.MINUS + '0.2', '0'])
    ax.set_xticks(xt)
    ax.set_xlabel(lab, labelpad=1)
    if j != 0:
        ax.text(
            0.05,
            0.25,
            'at the input size',
            color=S.IMG,
            transform=ax.transAxes,
            va='bottom',
            fontsize=S.FS,
        )
        ax.text(
            0.05,
            0.07,
            'full image (dashed)',
            color=S.SUB,
            transform=ax.transAxes,
            va='bottom',
            fontsize=S.FS,
        )
txt(
    xd - 0.40,
    yb + hb / 2,
    'change in vision-win rate',
    rotation=90,
    ha='center',
    va='center',
    fontsize=S.FS,
)
S.letter(fig, xd - 0.42, yb + hb + 0.07, LET['g'])
txt(
    xd - 0.29,
    yb + hb + 0.07,
    'blur and noise dose',
    ha='left',
    va='baseline',
    fontweight='bold',
    fontsize=S.FS,
)
if MODE == 'cues':
    bb = Bbox([[0, 0], [W, YCUT]])
    fig.savefig(OUT + '.pdf', bbox_inches=bb)
    fig.savefig(OUT + '.png', dpi=300, bbox_inches=bb)
    print('wrote', OUT + '.pdf')
else:
    S.save(fig, OUT)
