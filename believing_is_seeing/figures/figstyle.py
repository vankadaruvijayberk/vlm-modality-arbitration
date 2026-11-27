"""Shared figure style. Every figure script imports this.

Figures are drawn at printed size (6.875 in full width, 3.25 in one column) in one sans family.
Okabe-Ito colors: blue is the image side, vermillion the prior side. Plotted means carry 95% intervals."""

import matplotlib as mpl
from matplotlib import font_manager as fm

FULL_W, COL_W = 6.875, 3.25
# Okabe-Ito
IMG = '#0072B2'  # image side: image positions, image-wins, the object, precision weight, fitted subspace, input-size dose
PRIOR = '#D55E00'  # prior side: prior-wins, prior weight, prior-agreeing items
INK = '#222222'  # answer position (a site, not a side), zero lines
GREEN = '#009E73'  # other prompt positions
CTRL = (
    '#8a8a8a'  # rest of the image, full-size dose, random / variance-matched / off-block controls
)
SUB, MUTE, GRID = '#555555', '#9a9994', '#e3e3e3'
MODEL_COL = {
    'LLaVA-NeXT': '#CC79A7',
    'LLaVA-1.5': '#E69F00',
    'BakLLaVA': '#009E73',
    'Qwen2.5-VL': '#56B4E9',
}
MODEL_MK = {'LLaVA-NeXT': 's', 'LLaVA-1.5': 'o', 'BakLLaVA': 'D', 'Qwen2.5-VL': '^'}
FS, FS_B, FS_LET = 7.0, 7.5, 9.0
LW, LW_CTRL, LW_CI, MS = 1.2, 0.8, 0.9, 3.0
MINUS = '−'


def use(font='Inter'):
    names = {f.name for f in fm.fontManager.ttflist}
    if font not in names:
        raise RuntimeError(
            f'font {font!r} is not installed; install it or pass another family (no silent fallback)'
        )
    mpl.use('Agg')
    mpl.rcParams.update(
        {
            'font.family': font,
            'font.size': FS,
            'mathtext.fontset': 'custom',
            'mathtext.rm': font,
            'mathtext.it': f'{font}:italic',
            'mathtext.bf': f'{font}:bold',
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
            'axes.linewidth': 0.5,
            'axes.edgecolor': MUTE,
            'axes.labelcolor': INK,
            'axes.labelsize': FS,
            'axes.titlesize': FS_B,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.unicode_minus': True,
            'xtick.color': SUB,
            'ytick.color': SUB,
            'xtick.labelsize': FS,
            'ytick.labelsize': FS,
            'xtick.major.width': 0.5,
            'ytick.major.width': 0.5,
            'xtick.major.size': 2,
            'ytick.major.size': 2,
            'legend.fontsize': FS,
            'legend.frameon': False,
            'text.color': INK,
            'lines.linewidth': LW,
            'lines.markersize': MS,
            'text.hinting': 'no_hinting',
            'savefig.dpi': 300,
            'figure.dpi': 150,
        }
    )


def letter(fig, x_in, y_in, s):
    """Panel letter at a position given in inches from the lower-left corner of the figure."""
    w, h = fig.get_size_inches()
    fig.text(x_in / w, y_in / h, s, fontsize=FS_LET, fontweight='bold', va='baseline', ha='left')


def ax_in(fig, x, y, w, h, **kw):
    """Axes rectangle given in inches (lower-left origin)."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def save(fig, out):
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=300)
    print('wrote', out + '.pdf')
