# Saved tables of paper 1

Converted from the cache files of `experiments/01_heads_and_geometry.ipynb`. `item` and `ex_idx` number
the 435 conflicts in the order of the filtered dataset.

| File | Content |
|---|---|
| `items.csv` | Per item: `image_wins` (logit rule) and `image_wins_rank_rule` (rank rule), the token ids of the prior answer and the image answer, and the summed contribution of each head set to the image-minus-prior logit direction |
| `heads.json` | The twenty image heads and the twenty prior heads as (layer, head) pairs. The notebooks call them `cfact_heads` and `fact_heads` |
| `head_ablation.csv` | Logit gap of 120 held-out items at baseline, with the image heads zeroed, and with the prior heads zeroed |
| `head_scaling.csv` | Mean logit gap when the two head sets are scaled in opposite directions by `gamma` |
| `whole_image_geometry.csv`, `whole_image_geometry_corr.csv` | Eight geometry measures over all image tokens of each item, and their correlation with the outcome with bootstrap intervals |
| `attended_geometry.parquet` | The same measures over the top-`k` tokens. `mode` is which tokens: attended by the image heads (`cfact`), by the prior heads (`fact`), uniform, or random. `arb` is the outcome (1 when the image wins) |
| `attended_geometry_corr.csv`, `attended_geometry_fdr.csv` | Correlation of each measure with the outcome per `mode` and `k`, and the same with false-discovery-rate correction |
| `geometry_k40.csv` | Written by `../analysis/heads_and_geometry.py`: the correlations at k = 40 |
