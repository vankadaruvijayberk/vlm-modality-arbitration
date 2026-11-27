import os, re, sys

from replay import replay

FW = 6.875


def band(t):
    s = t['t']
    if re.fullmatch(r'\d+-\d+', s):
        return dict(s=s.split('-')[0])
    if re.fullmatch(r'[\d\- ]+', s) and len(s) > 5:
        x0, _, x1, _ = t['bbox']
        W = x1 - x0
        out = []
        for m in re.finditer(r'\d{1,2}-\d{2}', s):
            out.append(
                (m.group(0).split('-')[0], x0 + W * (m.start() + len(m.group(0)) / 2) / len(s))
            )
        return dict(multi=out)
    if s == 'layer band':
        return dict(s='first layer of the 4-layer band')
    m = {
        'image tokens, conflict': 'image, conflict',
        'answer position, conflict': 'answer, conflict',
        'image tokens, prior agrees': 'image, prior agrees',
        'answer position, prior agrees': 'answer, prior agrees',
    }
    if s in m:
        return dict(s=m[s])


def rel(t):
    s = t['t']
    if ': object' in s or ': surround' in s:
        return dict(drop=True)


def nb(t):
    s = t['t']
    if s == 'LLaVA-NeXTLLaVA-1.5':
        x0, _, x1, _ = t['bbox']
        W = x1 - x0
        return dict(multi=[('NeXT', x0 + W * 10 / 19 / 2), ('1.5', x1 - W * 9 / 19 / 2)])
    if t['cy'] > 130 and t['cx'] < 400 and s in ('LLaVA-NeXT', 'LLaVA-1.5', 'BakLLaVA'):
        return dict(s={'LLaVA-NeXT': 'NeXT', 'LLaVA-1.5': '1.5', 'BakLLaVA': 'Bak'}[s])
    if s.endswith('% dep.'):
        return dict(s=s.replace(' dep.', ''))
    if t['cx'] > 425 and t['cy'] < 55 and s in ('LLaVA-NeXT', 'LLaVA-1.5', 'BakLLaVA'):
        return dict(drop=True)
    if s == 'text-only':
        return dict(s='text')
    if s == 'centered':
        return dict(s='readout')
    if s == 'readout' and t['cy'] > 138:
        return dict(drop=True)


def ctl(t):
    if t['t'] == 'random heads':
        return dict(s='rand. heads')


J = [
    ('fig19_head_layers', dict(width_in=FW, tmap={'LLaMA-3.2-V': 'Llama-3.2'})),
    ('fig_band_map_prior_agreeing', dict(width_in=FW, recolor={'#d55e00': '#222222'}, tfn=band)),
    ('fig11_necessity_both', dict(width_in=FW)),
    ('fig21_loud_quiet', dict(width_in=4.0)),
    ('fig05_dose_curves', dict(width_in=FW)),
    ('fig08_steering_arms', dict(width_in=FW, pad=(0, 0, 16, 0))),
    ('fig8_controls', dict(width_in=FW, tfn=ctl)),
    (
        'fig9_steering_relational',
        dict(width_in=FW, tfn=rel, drop_rect=[(48, 25, 62, 47.5), (136, 25, 150.5, 47.5)]),
    ),
    (
        'fig_cue_combination_fit',
        dict(
            width_in=4.1,
            tfn=lambda t: dict(drop=True) if t['t'] in ('a', 'b') and t['cx'] > 150 else None,
        ),
    ),
    ('fig18_projector_only', dict(width_in=5.2)),
    ('fig20_alignment', dict(width_in=4.0)),
    ('fig16_early_exit', dict(width_in=4.0)),
    ('fig13_readout_depth', dict(width_in=FW)),
    ('fig22_benchmarks', dict(width_in=4.2)),
    ('fig14_naturalbench', dict(width_in=FW, tfn=nb, drop_rect=[(425, 25, 442, 53)])),
    ('fig17_lever', dict(width_in=FW)),
    ('fig15_crossmodel', dict(width_in=3.1, tmap={'0.97': '0.98', '0.91': '0.92'})),
    (
        'fig06_object_vs_rest',
        dict(crop=(268, 0, 541, 152), scale=1.0, out='fig06_object_vs_rest_b'),
    ),
]
only = sys.argv[1:]
os.makedirs('out', exist_ok=True)
for n, k in J:
    if only and n not in only:
        continue
    out = k.pop('out', n)
    replay(n, 'out/' + out, **k)
