"""Read text and vector marks out of a matplotlib PDF (one page)."""

import os, sys, fitz

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'originals', '')


def hexc(c):
    if c is None:
        return None
    return '#%02x%02x%02x' % tuple(int(round(255 * v)) for v in c[:3])


def load(name):
    p = fitz.open(FIG + name + '.pdf')[0]
    T = []
    for b in p.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            s = ''.join(sp['text'] for sp in l['spans']).strip()
            if s:
                T.append(
                    dict(
                        t=s,
                        x=(l['bbox'][0] + l['bbox'][2]) / 2,
                        y=(l['bbox'][1] + l['bbox'][3]) / 2,
                        bbox=tuple(round(v, 1) for v in l['bbox']),
                        size=round(l['spans'][0]['size'], 1),
                        dir=l['dir'],
                    )
                )
    D = []
    for d in p.get_drawings():
        items = d['items']
        pts = []
        kind = ''.join(sorted(set(i[0] for i in items)))
        for it in items:
            if it[0] == 'l':
                pts += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
            elif it[0] == 're':
                r = it[1]
                pts += [(r.x0, r.y0), (r.x1, r.y1)]
            elif it[0] == 'c':
                pts += [(it[1].x, it[1].y), (it[4].x, it[4].y)]
            elif it[0] == 'qu':
                q = it[1]
                pts += [(q.ul.x, q.ul.y), (q.lr.x, q.lr.y)]
        # dedupe consecutive
        P = []
        for q in pts:
            if not P or abs(P[-1][0] - q[0]) > 1e-6 or abs(P[-1][1] - q[1]) > 1e-6:
                P.append(q)
        D.append(
            dict(
                kind=kind,
                fill=hexc(d.get('fill')),
                stroke=hexc(d.get('color')),
                w=d.get('width'),
                dash=d.get('dashes'),
                rect=tuple(round(v, 2) for v in d['rect']),
                pts=P,
                n=len(items),
                fo=d.get('fill_opacity'),
                so=d.get('stroke_opacity'),
            )
        )
    return p.rect, T, D


if __name__ == '__main__':
    R, T, D = load(sys.argv[1])
    print('page', R)
    for t in sorted(T, key=lambda t: (round(t['x'] / (R.width / 8)), t['y'])):
        print(
            'T %-40s x%6.1f y%6.1f s%.1f %s'
            % (t['t'][:40], t['x'], t['y'], t['size'], '' if t['dir'] == (1.0, 0.0) else 'rot')
        )
    for d in D:
        r = d['rect']
        print(
            'D',
            d['kind'],
            d['n'],
            'fill',
            d['fill'],
            'str',
            d['stroke'],
            'w',
            d['w'],
            'dash',
            d['dash'],
            'rect',
            r,
            'npts',
            len(d['pts']),
        )
