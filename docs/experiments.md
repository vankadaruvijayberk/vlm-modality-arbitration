# Experiments and outcomes

One page for both papers: each experiment, what came out, and where the code and the saved output are.
Results that did not come out as predicted are listed with the rest.

The numbers are the papers' numbers. "Recomputed" marks those that a script in this repository
recomputes from the saved per-item tables (`pytest` checks them against the paper). The others come from
GPU runs. For paper 2 the printed reports of those runs are in
[`believing_is_seeing/results/reports/`](../believing_is_seeing/results/reports/). For paper 1 some
results have no saved output, see [`provenance.md`](provenance.md).

## Paper 1: Trust What They Can Discern

One model, LLaVA-NeXT-Mistral-7B, on WHOOPS-AHA conflicts. Notebooks are in
[`trust_what_they_can_discern/experiments/`](../trust_what_they_can_discern/experiments/).

| Experiment | Outcome | Code and status |
|---|---|---|
| Conflict set and outcomes | Of 500 items, 435 are conflicts (the prior's answer wins without the image). The model sides with the image on 334 | `01_heads_and_geometry.ipynb`. Recomputed |
| Head selection, ablation and scaling, repeating Ortu et al. | The summed signal of the image heads correlates with the outcome at r = 0.51, that of the prior heads at r = -0.51. Ablating the image heads lowers the logit gap from 3.625 to 2.264, ablating the prior heads raises it to 4.296. Scaling the heads moves it from 1.79 to 4.98 | `01_heads_and_geometry.ipynb`. Recomputed by [`analysis/heads_and_geometry.py`](../trust_what_they_can_discern/analysis/heads_and_geometry.py) |
| Dose curves: one image property edited in graded steps | Saturation raises the image-win rate from 0.72 to 0.81 (rho +0.97). Blur and noise lower it (rho -0.94 each). Contrast and luminance are best at the unedited image. JPEG compression and lower resolution change little until they are extreme. Sharpening does not raise the rate above the clean image | `03_property_families.ipynb`. No saved output; values of a September 2026 rerun are in `provenance.md` |
| Linear probe of the outcome | From the model's layer-20 representation of the attended image tokens: AUC 0.710 ± 0.031. On matched folds it is 0.692 against 0.621 for DINOv3 features of the same image, and the gap widens to +0.156 when both are reduced to 64 dimensions. DINOv3 alone, 5-fold: 0.600 ± 0.072 (supplement) | `05_dino_standalone.ipynb`, `06_internal_vs_external_probe.ipynb`. No saved output; rerun values in `provenance.md` |
| 38 properties in eight families, partial correlations with FDR correction within each family | Three survive: overlap with the concept direction, a per-example decodability score, and the size of the attended region (partial r +0.174, p = 0.0003). Separation from the language prior, texture, depth and the shape of the attended region do not predict the outcome | `03_property_families.ipynb`, `04_texture_depth_dino.ipynb`. No saved output |
| Region from a saliency map against region from attention | Saliency maps overlap the region the heads attend to at a median IoU of 0.016, so every region property uses the attention-derived region | `03_property_families.ipynb` |
| Geometry of the attended image tokens | Correlations with the outcome at k = 40 attended tokens, shown as a heatmap in the supplement | `01_heads_and_geometry.ipynb`. Recomputed, written to `results/geometry_k40.csv` |

## Paper 2: Believing Is Seeing

Eleven open models from eight architectures, twelve further checkpoints and three API models. One
notebook, [`X_arch.ipynb`](../believing_is_seeing/experiments/X_arch.ipynb), runs the common protocol on
every open model. [`RESULTS.md`](../believing_is_seeing/RESULTS.md) maps every table, figure and supplement
section to its notebook and report.

### Clarity of the image against strength of the prior (Sec. 4)

| Experiment | Outcome | Code and status |
|---|---|---|
| Additive model: logit P(image wins) = a · log precision - b · prior + c, fit on blur and noise doses | The intervals of a and b exclude zero on ten of eleven models. On Gemma-3 the interval of b includes zero on the main split | [`analysis/additive_fit.py`](../believing_is_seeing/analysis/additive_fit.py). Recomputed |
| The same fit on twelve further checkpoints (other sizes, training stages, thinking on and off) | Same signs of both weights | `X_arch.ipynb`, `S_stage_sweep.ipynb`. Report |
| Do the two cues interact | A dose-by-prior term stays inside the pre-specified bound on 11 of 13 fits. On the seven fits with the dose at a fixed input size, the strongest blur lowers the image-win rate by 20 to 48 points in every prior tertile | `cpu/RQ_rule.py`, `cpu/util_rulecmp.py`. Report; both rerun on the grids in the repository |
| Moving the prior within an item with a text prefix (three LLaVA models) | The decision moves in the predicted direction. The within-item weight is 1.7 to 3.0 times the between-item weight, so the pre-specified equality fails | `M_prior_manip.ipynb`, `C5_manip.ipynb`. Report |
| Second source, ViLP | Both weights positive on all ten open models run | `X_arch.ipynb`, `cpu/util_rulecmp.py`. Report |
| How much the two cues explain | 3 to 10% of held-out deviance. They give the direction of each effect and do not predict single decisions | `cpu/util_rulecmp.py`. Report |
| Blur applied to the full-size image against blur applied at the model's input size | On three fixed-input models the precision weight is 0.06, 0.07 and -0.01 on the full-size image and 0.31, 0.31 and 0.33 at the input size | `X_arch.ipynb`. Report |
| Three API models (GPT-6.1 Sol, Claude Sonnet 5.5, Gemini 4 Argon) | Precision weight positive on each. They keep the image's answer on 0.83 to 0.91 of items under an object crop and on 0.30 to 0.51 under a random crop | `FR_frontier.ipynb`. Report |

### The contradicting object (Sec. 5)

| Experiment | Outcome | Code and status |
|---|---|---|
| The same edit on the object, on the rest of the image, or on a same-size region elsewhere | On ten of eleven models the object edit lowers the margin more than the rest under gray, blur and noise. Blurring the object alone lowers it by 0.59 to 1.91 logits. Graying a same-size region elsewhere moves it by at most 0.13. On Gemma-3 the difference does not hold for gray | [`analysis/object_vs_rest.py`](../believing_is_seeing/analysis/object_vs_rest.py). Recomputed |
| Object pasted back at 0.5 to 1.5 times its size | At half size the margin falls by 0.60 to 1.08 logits on four models. Enlarging the object does not raise it | `three_llava_models/G_encoderlaw_sizedose.ipynb`, `three_llava_models/P2_qwen_battery.ipynb`, `figures/fig_sizedose.py`. Report |
| Sharpening or raising contrast on the object (pre-specified prediction: it raises the image-win rate) | Fails on all nine models tested | `X_arch.ipynb` unit N. Report |
| Cropping the image to the object | The image-win rate falls on eight of nine models | `X_arch.ipynb` unit N. Report |
| Restoring the object alone on a strongly blurred image | Raises the image-win rate by 10 to 35 points on all nine models. Restoring an equal area elsewhere changes little | [`analysis/restore_control.py`](../believing_is_seeing/analysis/restore_control.py). Recomputed |

### Where the decision is made (Sec. 6)

| Experiment | Outcome | Code and status |
|---|---|---|
| Band map: activations of a grayscale copy patched into the clean run in one of eight bands of layers, at the image positions or at the answer position | The evidence leaves the image positions and reaches the answer position between 0.53 and 0.74 of depth on the eleven models, and between 0.45 and 0.72 on further checkpoints | [`analysis/crossing_depth.py`](../believing_is_seeing/analysis/crossing_depth.py). Recomputed |
| The same map with a different image of the same scene as donor | The route through the question tokens differs across models, and the crossing depth shifts with the donor | `X_arch.ipynb`, `cpu/BQ_donor.py`. Report |
| Ablating the 20 arbitration heads, chosen on one half of the items and tested on the other | Reverses 4 to 25% of image wins on seven of eight architectures, against at most 6.5% for random heads of the same layers | `X_arch.ipynb` unit H. Report |
| Amplifying the heads by 3 | Reverses 12 to 33% of held-out prior wins on nine models, more than random heads of the same layers on eight. As a correction it does not meet the pre-specified criteria in full on any model: where it beats random heads on both sources, 2.7 to 12.3% of the image wins on ViLP are lost | `cpu/KQ_dial.py`. Report |
| The same analysis on items where image and prior agree | The crossing is in the same band or the adjacent one on all nine models | `A_bandmap_agree.ipynb`, `X_arch.ipynb`. Report |

### The image-token subspace (Sec. 7)

| Experiment | Outcome | Code and status |
|---|---|---|
| Top 256 principal components of the image-token residuals, three LLaVA models | Patching the subspace recovers about two thirds of the gray edit's effect, no more than its share of the variance. Projecting it out reverses 34 to 42% of image wins and 3 to 5% of prior wins | `B_subspace_controls.ipynb`, `three_llava_models/K_controls.ipynb`. Report |
| The same test with three pre-specified criteria on the other architectures | Holds on four of six models. Fails on Gemma-3 (a random subspace reverses more) and on Idefics2 (just short of one criterion) | `X_arch.ipynb`. Report |

### Reading the decision, and natural photographs (Sec. 8 and 9)

| Experiment | Outcome | Code and status |
|---|---|---|
| Readout: the mid-depth residual projected on the two candidate answers, no training | Predicts the decision at 0.80 to 0.83 AUROC at layer 20 on the LLaVA models. Weaker on models that cross later | Supp. J, M and P, see `RESULTS.md`. Report |
| Readout on NaturalBench photographs (three LLaVA models) | 0.88 to 0.98 AUROC after centering the yes-minus-no margin | `three_llava_models/J_naturalbench_instrument.ipynb`. Report |
| Object against rest on photographs (pre-specified: ratio of at least 2) | Fails: pooled ratios 0.76 to 0.92 | `E_naturalbench_objects.ipynb`. Report |
| Attention steering and direction injection as corrections on photographs | Steering changes accuracy on conflicting items by at most 0.7 points. Injection raises it by 2.9 to 13.6 points and lowers accuracy on consistent items by 2.9 to 11.8, so overall accuracy falls by 0.6 to 1.7 points | `three_llava_models/N_final_sweep.ipynb`, `P3_realphoto_lever_exit.ipynb`. Report |

## What did not hold

Collected from the tables above and from [`prespecified_tests.md`](prespecified_tests.md):

- No edit of a clean image raised the image-win rate: sharpening, contrast, enlarging the object and
  cropping to it all failed. Edits help only where the object was degraded first.
- Amplifying the arbitration heads recovers at most a third of the overridden items and costs image wins
  elsewhere.
- The image-token subspace result fails on Gemma-3 and on Idefics2, and a second checkpoint changes the
  verdict on three architectures.
- On natural photographs the object does not outweigh the rest of the image, and neither steering nor
  injection corrects prior override.
- The two cues explain 3 to 10% of held-out deviance.
- Of the 19 pre-specified tests of paper 2, two were met on every model, seven failed, seven were mixed
  across models and three could not be completed.
- Paper 1: generic image quality, the amount of attention, separation from the language prior, texture
  and depth do not move the outcome, and a saliency map does not find the region that matters.
