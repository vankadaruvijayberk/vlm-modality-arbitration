"""Re-typeset an old matplotlib figure PDF: every vector mark is replayed 1:1 (same geometry, so the plotted data are
unchanged by construction); every text label is set again in the paper's font.
"""

import os, sys, re, math, warnings

warnings.filterwarnings('ignore')
import numpy as np, fitz

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import figstyle as S

S.use()
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

mpl.rcParams['lines.scale_dashes'] = False
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'originals', '')
CAP = {0: 'butt', 1: 'round', 2: 'projecting'}
JOIN = {0: 'miter', 1: 'round', 2: 'bevel'}


def _path(items):
    V, C = [], []
    last = None

    def mv(p):
        if last is None or abs(last[0] - p[0]) > 1e-4 or abs(last[1] - p[1]) > 1e-4:
            V.append(p)
            C.append(Path.MOVETO)

    for it in items:
        k = it[0]
        if k == 'l':
            a, b = (it[1].x, it[1].y), (it[2].x, it[2].y)
            mv(a)
            V.append(b)
            C.append(Path.LINETO)
            last = b
        elif k == 'c':
            a = (it[1].x, it[1].y)
            mv(a)
            for q in it[2:5]:
                V.append((q.x, q.y))
                C.append(Path.CURVE4)
            last = (it[4].x, it[4].y)
        elif k == 're':
            r = it[1]
            V += [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1), (r.x0, r.y0)]
            C += [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
            last = None
        elif k == 'qu':
            q = it[1]
            V += [
                (q.ul.x, q.ul.y),
                (q.ur.x, q.ur.y),
                (q.lr.x, q.lr.y),
                (q.ll.x, q.ll.y),
                (q.ul.x, q.ul.y),
            ]
            C += [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
            last = None
    return Path(np.array(V), C) if V else None


def texts(page):
    T = []
    for b in page.get_text('rawdict')['blocks']:
        for l in b.get('lines', []):
            groups = []
            for x in l['spans']:
                x['text'] = ''.join(c['c'] for c in x['chars'])
                if not x['text'].strip():
                    continue
                if (
                    groups
                    and groups[-1][-1]['font'] != x['font']
                    and 'Bold' not in x['font']
                    and 'Bold' not in groups[-1][-1]['font']
                    and x['bbox'][0] - groups[-1][-1]['bbox'][2] < 0.6 * x['size']
                ):
                    groups[-1].append(x)
                else:
                    groups.append([x])
            for g in groups:
                s = ''.join(x['text'] for x in g).strip()
                bb = (
                    min(x['bbox'][0] for x in g),
                    min(x['bbox'][1] for x in g),
                    max(x['bbox'][2] for x in g),
                    max(x['bbox'][3] for x in g),
                )
                T.append(
                    dict(
                        t=s,
                        bbox=bb,
                        size=max(x['size'] for x in g),
                        dir=l['dir'],
                        color='#%06x' % g[0]['color'],
                        bold='Bold' in g[0]['font'],
                        italic=len(g) == 1
                        and ('Oblique' in g[0]['font'] or 'Italic' in g[0]['font']),
                    )
                )
    return T


def replay(
    name,
    out,
    width_in=None,
    scale=None,
    crop=None,
    recolor=None,
    tmap=None,
    drop=(),
    move=None,
    anchor=None,
    size=None,
    min_pt=7.0,
    pad=(0, 0, 0, 0),
    post=None,
    keep_white=True,
    tfn=None,
    drop_rect=(),
):
    doc = fitz.open(FIG + name + '.pdf')
    page = doc[0]
    R = page.rect
    x0, y0, x1, y1 = crop or (0, 0, R.width, R.height)
    x0 -= pad[0]
    y0 -= pad[1]
    x1 += pad[2]
    y1 += pad[3]
    W, H = x1 - x0, y1 - y0
    scale = scale or width_in * 72 / W
    fig = plt.figure(figsize=(W * scale / 72, H * scale / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis('off')
    recolor = {k.lower(): v for k, v in (recolor or {}).items()}

    def col(c, op):
        if c is None:
            return 'none'
        h = '#%02x%02x%02x' % tuple(int(round(255 * v)) for v in c[:3])
        h = recolor.get(h, h)
        rgb = mpl.colors.to_rgb(h)
        return (*rgb, 1.0 if op is None else op)

    D = page.get_drawings(extended=True)
    z = 1
    clips = []
    IMR = [rr for im_ in page.get_images(full=True) for rr in page.get_image_rects(im_[0])]
    from matplotlib.patches import Rectangle

    for d in D:
        lvl = d.get('level', 0)
        while clips and clips[-1][0] >= lvl:
            clips.pop()
        if d['type'] == 'clip':
            clips.append((lvl, d.get('scissor') or d['rect']))
            continue
        if d['type'] == 'group':
            continue
        r = d['rect']
        if any(q[0] <= r.x0 and q[1] <= r.y0 and r.x1 <= q[2] and r.y1 <= q[3] for q in drop_rect):
            continue
        if (
            'f' in d['type']
            and 's' not in d['type']
            and d.get('fill')
            and min(d['fill'][:3]) > 0.995
            and r.width > 30
            and r.height > 30
        ):
            continue  # axes backgrounds
        if crop and (
            r.x1 < crop[0] - 0.5
            or r.x0 > crop[2] + 0.5
            or r.y1 < crop[1] - 0.5
            or r.y0 > crop[3] + 0.5
        ):
            continue
        if abs(r.width - R.width) < 1 and abs(r.height - R.height) < 1:
            continue  # page background
        p = _path(d['items'])
        if p is None:
            continue
        fc = col(d.get('fill'), d.get('fill_opacity')) if 'f' in d['type'] else 'none'
        if (
            fc != 'none'
            and d.get('fill')
            and min(d['fill'][:3]) > 0.995
            and any(
                r.x0 <= q.x0 + 1 and r.y0 <= q.y0 + 1 and r.x1 >= q.x1 - 1 and r.y1 >= q.y1 - 1
                for q in IMR
            )
        ):
            fc = 'none'  # white panel behind an image
        ec = col(d.get('color'), d.get('stroke_opacity')) if 's' in d['type'] else 'none'
        lw = (d.get('width') or 0) * scale if 's' in d['type'] else 0
        ls = '-'
        ds = d.get('dashes') or ''
        m = re.match(r'\[\s*([^\]]*)\]\s*([\d.]+)', ds)
        if m and m.group(1).strip():
            arr = [float(v) * scale for v in m.group(1).split()]
            if len(arr) % 2:
                arr = arr * 2
            ls = (float(m.group(2)) * scale, arr)
        pp = PathPatch(
            p,
            facecolor=fc,
            edgecolor=ec,
            lw=lw,
            linestyle=ls,
            zorder=z,
            capstyle=CAP.get((d.get('lineCap') or (0,))[0], 'butt'),
            joinstyle=JOIN.get(int(d.get('lineJoin') or 0), 'miter'),
        )
        ax.add_patch(pp)
        z += 1
        if clips:
            c = clips[-1][1]
            if c.width < R.width - 1 or c.height < R.height - 1:
                pp.set_clip_path(Rectangle((c.x0, c.y0), c.width, c.height, transform=ax.transData))
    for img in page.get_images(full=True):
        xref = img[0]
        for rr in page.get_image_rects(xref):
            if crop and (rr.x1 < crop[0] or rr.x0 > crop[2]):
                continue
            pix = fitz.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            ax.imshow(
                a,
                extent=(rr.x0, rr.x1, rr.y1, rr.y0),
                interpolation='nearest',
                aspect='auto',
                zorder=0.5,
            )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    rects = [d['rect'] for d in D if d['type'] not in ('clip', 'group')]
    tmap = tmap or {}
    move = move or {}
    anchor = anchor or {}
    size = size or {}
    for t in texts(page):
        bb = t['bbox']
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        if crop and not (crop[0] - 1 <= cx <= crop[2] + 1 and crop[1] - 1 <= cy <= crop[3] + 1):
            continue
        s = t['t']
        if s in drop:
            continue
        key = s
        s = tmap.get(s, s)
        s = (
            re.sub(r'^-(?=[\d.])', S.MINUS, s).replace(' -', ' ' + S.MINUS)
            if re.search(r'(^| )-[\d.]', s)
            else s
        )
        ang = math.degrees(math.atan2(-t['dir'][1], t['dir'][0]))
        ov = (tfn(dict(t=key, cx=cx, cy=cy, bbox=bb)) or {}) if tfn else {}
        if ov.get('drop'):
            continue
        if ov.get('multi'):
            for ms, mx in ov['multi']:
                ax.text(
                    mx,
                    cy,
                    ms,
                    fontsize=max(t['size'] * scale, min_pt),
                    ha='center',
                    va='center',
                    color=S.INK,
                    zorder=1000,
                )
            continue
        s = ov.get('s', s)
        fs = ov.get('fs', size.get(key, max(t['size'] * scale, min_pt)))
        ha = ov.get('ha', anchor.get(key))
        if ha is None:
            ha = 'center'
            if abs(ang) < 1:
                for r in rects:
                    yc = (r.y0 + r.y1) / 2
                    if bb[1] - 1 <= yc <= bb[3] + 1 and r.width <= 30 and r.height <= 12:
                        if bb[0] - 12 <= r.x1 <= bb[0] - 0.5:
                            ha = 'left'
                            break
                        if bb[2] + 0.5 <= r.x0 <= bb[2] + 9 and r.width <= 6:
                            ha = 'right'
        x = {'center': cx, 'left': bb[0], 'right': bb[2]}[ha]
        dx, dy = move.get(key, (0, 0))
        dx += ov.get('dx', 0)
        dy += ov.get('dy', 0)
        ax.text(
            x + dx,
            cy + dy,
            s,
            fontsize=fs,
            rotation=ang,
            ha=ha,
            va='center',
            color=recolor.get(t['color'], t['color']) if t['color'] != '#000000' else S.INK,
            fontweight='bold' if t['bold'] and len(s) <= 2 else 'normal',
            fontstyle='italic' if t['italic'] else 'normal',
            zorder=1000,
            rotation_mode='anchor' if abs(ang) > 1 and abs(ang - 90) > 1 else 'default',
        )
    if post:
        post(fig, ax, scale)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png', dpi=200)
    plt.close(fig)
    print(
        name,
        '->',
        out,
        'size %.2f x %.2f in' % (W * scale / 72, H * scale / 72),
    )
