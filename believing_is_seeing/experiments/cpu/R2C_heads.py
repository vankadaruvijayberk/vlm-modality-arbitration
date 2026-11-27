# R2C_heads: depth of the heads ranked by estimated ablation effect, against the crossing depth (CPU, saved files only)


import os, glob, json, io
import numpy as np

if os.environ.get('R2C_ROOT'):
    ROOT = os.environ['R2C_ROOT']
else:
    from google.colab import drive

    drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/vlm-geometry-arbitration'
CACHE = f'{ROOT}/data'
UT = f'{CACHE}/runs/util'
XA = f'{CACHE}/runs/X_arch'
out = io.StringIO()


def P(s=''):
    print(s, flush=True)
    out.write(s + '\n')


P(
    '===== R2C (CPU, saved head files only): do heads ranked by estimated ablation effect lie past the crossing, as the attribution-ranked heads do? ====='
)
CROSS = dict(
    llava15_x=0.58,
    bakllava_x=0.59,
    qwen25vl7b_x=0.73,
    instructblip7b=0.55,
    idefics2_8b=0.57,
    lfm2vl3b=0.66,
    fuyu8b=0.74,
    emu3chat=0.68,
    llama32v11b=0.53,
    gemma3_12b=0.59,
)  # main Table 1
P(
    'crossing depths: main Table 1. rel = (layer + 1) / number of decoder layers, as saved by unit H.'
)
P(
    f"{'file':<44} {'ranked by':<12} {'median rel':>10} {'mean rel':>9} {'crossing':>9} {'past it':>8}  {'image-wins reversed: set / random mean [min, max]':<50} layers of the set"
)
for fp in sorted(glob.glob(f'{XA}/heads_x_*.json')):
    try:
        h = json.load(open(fp))
        name = os.path.basename(fp)[len('heads_x_') : -len('.json')]
        tag = name.replace('_xattn', '').replace('_grad', '')
        top = h.get('top') or []
        if not top:
            P(f'{name:<44} no head set saved')
            continue
        rel = np.array([t['rel'] for t in top], float)
        cr = CROSS.get(tag)
        past = f'{int((rel > cr).sum())}/{len(rel)}' if cr is not None else '-'
        a = (h.get('ablation') or {}).get('top', {}).get('image_wins_flipped', float('nan'))
        rs = (h.get('random_summary') or {}).get('image_wins_flipped', {})
        ab = f"{a:.3f} / {rs.get('mean', float('nan')):.3f} [{rs.get('min', float('nan')):.3f}, {rs.get('max', float('nan')):.3f}] ({rs.get('n', 0)} sets)"
        P(
            f"{name:<44} {str(h.get('select', 'dla')):<12} {np.median(rel):>10.3f} {rel.mean():>9.3f} {(f'{cr:.2f}' if cr is not None else '-'):>9} {past:>8}  {ab:<50} {sorted(int(t['layer']) for t in top)}"
        )
    except Exception as e:
        P(f'!!! {os.path.basename(fp)}: {type(e).__name__}: {str(e)[:200]}')
os.makedirs(UT, exist_ok=True)
open(f'{UT}/report_R2C_heads.txt', 'w').write(out.getvalue())
print('wrote report_R2C_heads.txt', flush=True)
