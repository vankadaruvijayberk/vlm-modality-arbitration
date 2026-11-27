# Vision-Language Models Trust What They Can Discern

Vijay Vankadaru and Vasha DuTell. Explainable Computer Vision Workshop (eXCV) at ECCV 2026, Proceedings
Track. Springer, in press. PDF: `../papers/trust_what_they_can_discern.pdf`, supplement beside it.

One model, LLaVA-NeXT-Mistral-7B, on the 500 WHOOPS-AHA items. After removing items where the image's
answer already wins without the image, 435 conflicts remain. The model sides with the image on 334.

## Folders

| Folder | Content |
|---|---|
| `experiments/` | The six notebooks, in the order they run. Outputs removed |
| `figures/` | The figure notebook, and the notebook that picks the examples of Fig. 1 by how concentrated the attention is |
| `results/` | Saved tables: item labels, head sets, head ablation and scaling, geometry of attended tokens. Columns are described in `results/README.md` |
| `analysis/` | One script that recomputes the head and geometry numbers from `results/` |

## Notebooks

All need a GPU. The published runs used a Colab GPU runtime with high RAM (the notebooks keep about 17 GB
of image-token representations in memory). They write their caches to
`vlm-geometry-arbitration/cache/` on Drive. They use `easyroutine` and `transformers` 4.51.1;
`05_dino_standalone.ipynb` needs `transformers` 4.56 or later and runs in its own runtime.

| File | What it does | Paper |
|---|---|---|
| `01_heads_and_geometry.ipynb` | Outcomes and the conflict filter, head selection, head ablation and scaling, the label check, geometry of the attended image tokens | Sec. 3, Sec. 4.4, supplement |
| `02_verification.ipynb` | Rebuilds the head sets and checks what the property families depend on: token-to-pixel mapping, re-inference after an edit, layer-20 representations | Sec. 3 |
| `03_property_families.ipynb` | Six property families at two scopes with partial correlations, and the dose curves (saturation, contrast, brightness, blur, noise, JPEG, resolution) | Sec. 4.1, 4.2, 4.4, 4.5 |
| `04_texture_depth_dino.ipynb` | Texture features, depth, DINOv3 encoding quality | Sec. 4.5, supplement |
| `05_dino_standalone.ipynb` | DINOv3 features and their probe, without loading LLaVA | Sec. 4.3 |
| `06_internal_vs_external_probe.ipynb` | Layer-20 probe against the DINOv3 probe on identical folds, and at matched dimension | Sec. 4.3 |

Run them in order: 02 writes the caches that 03 to 06 load.

## What can be recomputed here

```bash
python trust_what_they_can_discern/analysis/heads_and_geometry.py
```

prints the item counts, the mean layer of each head set, the head-signal correlations and the ablation and
scaling gaps, each beside the paper's value. All thirteen agree at the paper's printed precision. It also
prints the geometry correlations at k = 40 and writes them to `results/geometry_k40.csv`. The paper shows
those as a heatmap in the supplement, which was compared by hand.

The dose curves, the probe AUCs and the 38-property panel have no saved output in this repository. Their
notebooks are here; rerunning them needs a GPU. `../docs/provenance.md` gives the values of an independent
rerun made in September 2026.

## Notes

- Two outcome labels exist for each item (`results/items.csv`): the logit rule (`image_wins`) and the
  rank rule (`image_wins_rank_rule`). They agree on 433 of 435 items and both give 334 image wins. The
  geometry correlations use the logit rule. The head-signal correlations were computed before the label
  check and use the rank rule.
- The published runs did not seed additive noise or the random-token controls. The notebooks here set
  seed 0 in their first cells.
- Names in the code: `cfact` is the answer the image supports, `fact` the answer the prior supports.
