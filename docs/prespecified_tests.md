# Pre-specified tests and their outcomes (paper 2)

This page lists every test of *Believing Is Seeing* whose criterion was fixed before the run, with the
outcome. It follows Supp. O of the paper (`papers/believing_is_seeing.pdf`), which is the authoritative
version.

- 19 tests. Two were met on every model, seven failed, seven gave mixed outcomes across models, one lost
  its reference run, one could not be built and one was not run.
- The first column gives the result (met, failed, mixed across models, or not completed) and when the
  criterion was recorded: in the analysis plan before any experiment, or on a day of November 2026 at the
  time shown, before the run it applies to.
- Tests are on the three LLaVA models (LLaVA-NeXT, LLaVA-1.5, BakLLaVA) unless the row names others.
- The last column gives the supplement section with the full result and the notebook or script. Paths
  are relative to [`believing_is_seeing/experiments/`](../believing_is_seeing/experiments/).

## Criteria from the analysis plan

| Test | Criterion | Outcome | Where |
|---|---|---|---|
| **1. Additive model, held-out fit**<br>Mixed<br>Recorded: analysis plan | Held-out deviance explained above the 95th percentile of a permutation null, fit on boundary cells and scored on interior cells | Met on the eleven models of Table 1 and on eight of the twelve further checkpoints. On Gemma-3-4B, both MiMo-VL stages and the pretrained InternVL3.5 stage it fails on the main split. On LLaVA-1.5 it fails with the dose on the full-size image | Supp. H, P. `X_arch.ipynb`, `C_cuecomb_readout.ipynb` |
| **2. Within-item prior weight**<br>Failed<br>Recorded: analysis plan | Equal to the between-item weight b within 20% (two one-sided tests) | 1.7 to 3.0 times b. Different on LLaVA-NeXT, inconclusive on the other two, different on all three by item bootstrap | Supp. H. `M_prior_manip.ipynb`, `C5_manip.ipynb` |
| **3. Corpus counts, color conflicts**<br>Failed<br>Recorded: analysis plan | Controlled correlation with the prior of at least 0.3 | 0.12 to 0.17 on Dolma, 0.07 to 0.18 on RedPajama | Supp. H |
| **4. Band map on prior-agreeing items**<br>Met<br>Recorded: analysis plan | Same crossover band, and absolute difference under 0.10 with intervals including zero at both sites, classifies the handoff as transport | Transport on all three models | Supp. D. `A_bandmap_agree.ipynb` |
| **5. Equal-variance subspace control**<br>Not built<br>Recorded: analysis plan | 256 components outside the top-1,024 block, matched to the fitted subspace's variance within 5% | Cannot be built: the remaining spectrum reaches at most 2% of that variance. Recovery per unit variance is reported instead | Supp. E. `B_subspace_controls.ipynb` |
| **6. Reproduction of the first subspace run**<br>Reference discarded<br>Recorded: analysis plan | Each repeated value within 0.05 of the first run | Sufficiency: not testable, because the first run on LLaVA-1.5 and LLaVA-NeXT was discarded (altered forward pass). Necessity: within 0.05 wherever a first value exists | Supp. E, M |
| **7. Text premises, one shared circuit**<br>Failed<br>Recorded: analysis plan | Head-set Jaccard of at least 0.40 and cross-ablation ratio of at least 0.5 | Below the bar on all three models; outcome partial | Supp. G. `T_text_identity.ipynb` |
| **8. Relational conflicts, union mask**<br>Not run<br>Recorded: analysis plan | Steering onto the union of the two objects raises the margin | Not run |  |
| **9. Object against rest on photographs (NaturalBench)**<br>Failed<br>Recorded: analysis plan | Pooled object/rest ratio of the mean absolute margin shift of at least 2, with its interval excluding 1, on the final and the mid-depth margin, and the scale-1.0 recomposite covering zero | Pooled ratios 0.76 to 0.92 on the three models, every one below 1 | Supp. L. `E_naturalbench_objects.ipynb` |
| **10. Object-only enhancement (LLaVA-1.5, Idefics2, InstructBLIP-7B, LFM2-VL, Llama-3.2, Emu3, Gemma-3-12B, Qwen2.5-VL, Fuyu-8B)**<br>Failed<br>Recorded: analysis plan | Sharpening or contrast applied to the object alone raises the image-win rate above the clean image; falsified if it stays at the clean baseline | -4.5 to +0.8 points at six levels on the nine models. No interval lies above zero and four lie below it | Supp. P. `X_arch.ipynb` unit N |

## Criteria written during the study

| Test | Criterion | Outcome | Where |
|---|---|---|---|
| **11. Image-token subspace on other architectures**<br>Mixed<br>Recorded: Nov. 10th, 20:25 UTC | At the image positions, 256 dimensions: removal reverses more image wins than a random and an off-block control (A), more image wins than prior wins (B), and the subspace set to its mean gives at least half of the gap change of removing every image position, with controls under 0.2 (C) | Holds on InstructBLIP-7B, LFM2-VL-3B, Fuyu-8B and Emu3. Fails on Gemma-3-12B at A: a random subspace projected out reverses 47.6% of image wins against 30.0% for the fitted one. Fails on Idefics2 at C: the share is 0.51 [0.47, 0.57]. Other sizes: Gemma-3-27B fails A and C, InstructBLIP-13B fails B, LFM2-VL-1.6B fails C, LLaVA-1.5-13B and Qwen2.5-VL hold, a second Idefics2 checkpoint holds | Supp. P. `X_arch.ipynb` |
| **12. Language-prior subspace at the answer position**<br>Failed<br>Recorded: Nov. 10th, 17:00 UTC | Setting the top 256 principal components of text-only runs to their mean at the answer position reverses more prior wins than image wins, and more than a random and an image-run basis of equal rank; its share of the readout tracks the text-only prior and does not move with blur | 21 to 33% of prior wins against 4 to 6% of image wins and 5 to 7% for the random basis, but 19 to 25% for the image-run basis, with overlapping intervals. Its share of the readout falls by 0.40 to 1.84 logits under blur | Supp. E. `B_subspace_controls.ipynb` |
| **13. Heads on Gemma-3, ranked by estimated ablation effect**<br>Mixed<br>Recorded: Nov. 10th, 14:38 UTC | The 20 selected heads reverse more image wins than every one of 20 layer-matched random sets, and their median layer is after the crossing | Met at 4B (14.1% against at most 2.5%) and at 12B (7.4% against at most 2.5%). Formally met at 27B, where the set reverses 1.9% (3 items) against at most 0.6%; the paper does not count 27B as showing the heads | Supp. P. `X_arch.ipynb`, `cpu/R2C_heads.py` |
| **14. Subspace criterion A'**<br>Met<br>Recorded: Nov. 10th, 23:15 UTC | The fitted subspace set to its mean reverses more image wins than a random and an off-block control set to their means | Added after the results of InstructBLIP-7B, LFM2-VL-3B and Gemma-3-12B were known, so post hoc for those three, which meet it. Holds on the six models analyzed afterwards and on LLaVA-1.5-13B | Supp. P. `X_arch.ipynb` |
| **15. Additive model on a second source (ViLP)**<br>Mixed<br>Recorded: Nov. 11th, 18:55 UTC | Both weights positive with intervals that exclude zero, and held-out deviance above the 95th percentile of the permutation null | Met on nine of ten models. On Idefics2 both weights are positive; the held-out half fails on the main split and passes at the median of 50 splits | Supp. Q. `cpu/util_rulecmp.py` |
| **16. Head scaling as a correction**<br>Failed<br>Recorded: Nov. 11th, 19:20 to 19:40 UTC | (1) At a scale of 2 or 3 the selected heads reverse more prior wins than every random set, on WHOOPS and on ViLP; (2) the margin rises with the scale; (3) at the smallest scale meeting (1), at most 2% of image wins and of prior-agreeing answers are lost. Closed loop: a correction if its paired interval excludes zero on both sources | Not met in full on any of nine models (eight architectures). (1) holds on both sources on five and (2) on WHOOPS on all nine. (3) holds on none: where (1) holds, 2.7 to 12.3% of the ViLP image wins are lost. The closed loop is a correction on Fuyu only | Supp. P. `cpu/KQ_dial.py` |
| **17. No dose-by-prior interaction**<br>Mixed<br>Recorded: Nov. 11th, 20:45 to 21:00 UTC | Absent on a fit if the 95% interval of the change in a per standard deviation of the prior, as a share of a, lies inside ±0.5; present if the interval excludes zero | Inside the bound on all seven WHOOPS fits with the dose at a fixed input size, on four of the six native-resolution fits and on nine of the ten ViLP fits. Wider than the bound on LFM2-VL-3B and Gemma-3-4B and on full-size grids where a is near zero. Present on two of 28 fits (Gemma-3-12B on ViLP and the full-size grid of Llama-3.2, both negative) | Supp. Q. `cpu/RQ_rule.py` |
| **18. Handoff without a conflict**<br>Mixed<br>Recorded: Nov. 11th, 21:10 to 21:30 UTC | The same on a model if the 95% interval of the crossing on prior-agreeing items minus the crossing on conflicts lies inside ±0.10 of depth | With eight bands: inside on six of the nine models of Fig. 4, not resolved on Llama-3.2 and Emu3, earlier without a conflict on LFM2-VL-3B. With one layer per band: inside on six of nine | Supp. P. `X_arch.ipynb` |
| **19. Handoff with another edit as donor**<br>Mixed<br>Recorded: Nov. 11th, 22:37 UTC | Independent of the edit if the donor's crossing is in the same or the adjacent band as the gray crossing and the 95% interval of the difference lies inside ±0.10 of depth | Blur: met on four of nine models, not resolved on five, outside on none. Noise: same band on all four; interval inside on three and 0.004 past the margin on Idefics2 | Supp. P. `cpu/BQ_donor.py` |

## Further predictions of the plan

The plan made four predictions that are not rows of the tables. None held.

| Prediction | Outcome |
|---|---|
| A crossing between 0.55 and 0.70 of depth on every model | Measured 0.45 to 0.74; outside the range on five of fifteen models |
| No effect of attribute type once precision and prior are in the additive model | Attribute type improves the fit on every model |
| One function across models, with slopes within 20% | Inconclusive for every pair of models |
| A monotone shift of the weights across training stages | Not seen |

The plan also treated a crossing in the same band on prior-agreeing items as a result against a band that
is specific to conflict. The paper reports it as test 4.
