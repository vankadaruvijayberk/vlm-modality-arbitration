# Provenance

What stands behind the numbers in the two papers, what was rerun for this release, and what has no saved
output.

## Rerun for this release (CPU, from files in this repository)

| Result | Outcome |
|---|---|
| Paper 2, Table 1: image-win rate, weights a and b, eleven models | All values and intervals equal the paper |
| Paper 2, Table 1: crossing depth, eleven models | All equal the paper |
| Paper 2, Table 1: object minus rest, eleven models | Ten equal the paper. Qwen2.5-VL: -0.46 [-0.78, -0.16] against [-0.79, -0.16] in the paper, one bootstrap bound off by 0.01 |
| Paper 2, restoration control, nine models, three arms | All values and intervals equal the paper |
| Paper 2, `experiments/cpu/RQ_rule.py` on the per-item tables (through `run_local.py`) | The 14 grids it shares with the saved report agree to 13 significant digits |
| Paper 2, `experiments/cpu/util_rulecmp.py` on the per-item tables | The 13 grids it shares with the saved report agree on all 1,352 printed numbers |
| Paper 2, `experiments/cpu/q_fit.py` (Qwen2.5-VL weights) | a 0.126 [0.056, 0.196], b 0.140 [0.018, 0.262], the paper's 0.13 [0.06, 0.20] and 0.14 [0.02, 0.26] |
| Paper 2, Figs. 2 to 5 and three supplement figures | Text layer of each rebuilt PDF equals the figure in the paper |
| Paper 2, eighteen re-typeset supplement figures | Text layer of each rebuilt PDF equals the figure in the paper |
| Paper 1, counts, head depths, head-signal correlations, ablation and scaling gaps | All equal the paper at its printed precision |
| Paper 1, geometry correlations at k = 40 | Recomputed and written to `results/geometry_k40.csv`. Compared by hand with the values printed in the supplement heatmap (equal to two decimals). This comparison is not part of the tests |

`pytest` repeats the table checks. It does not cover the figures, the two as-run CPU scripts or the
geometry heatmap.

## Not rerun

No GPU experiment was rerun for this release. The reports under `believing_is_seeing/results/reports/` are
the output of the original runs between September and November 2026. For this release every number in
paper 2 was searched in these result files; all occur except those listed below. That search shows that a
value exists in a result file. Cell-by-cell checks cover the main-text tables and the tables added last.

The notebooks are the code as it was run, with outputs removed, file paths renamed and formatting
normalized. The formatting pass was checked to leave the syntax tree of every cell unchanged. They were
not executed again after that pass.

## Paper 2: numbers without a saved output

- Supp. A gives 1,133 valid conflicts for Qwen2.5-VL across all four sources. No result file contains this
  count. The pinned run gives 1,458 and the common-protocol run 1,470, each on three sources.
- Supp. P, table "Scaling the heads up", intervals at a scale of 3: for Emu3 the paper's interval is the
  one in `report_KQ_dial.txt`; the per-model reports of unit K give slightly different bootstrap intervals
  for the same point estimates (Emu3, Llama-3.2, Qwen2.5-VL).
- Qwen2.5-VL attention-steering values, corpus counts (table h6 and the text around it), and a few
  descriptive counts in Supp. A have no report in this repository.
- The Qwen2.5-VL band map, head ablation and object edits come from a job that stopped before writing its
  report. The values are in the per-item tables and in `figures/data/figdata_main.json`.
- The first Emu3 report for the gray band map and the full-size dose grid was overwritten by a later run.
  The values are in the per-item tables.
- Job files: `configs/jobs/` holds 172 job files: 159 for `X_arch.ipynb`, 8 for `S_stage_sweep.ipynb`, 3
  for `AT_arbtrace.ipynb` and one each for `B_subspace_controls.ipynb` and `FR_frontier.ipynb`. Most of
  the X_arch jobs ran on an earlier version of the notebook than the one here (`notebook_version` in the
  file). Earlier versions differ by the units added later and by fixes; only the final version is
  included. The API runs have no job file that records model ids; the ids are in the first line of each
  report in `results/reports/FR_frontier/`. `report_FR_gem31pro.txt` is a 126-call pilot and is not one
  of the three API models of the paper.

## Paper 2: figures

- Figs. 2 to 4: `figures/data/figdata_main.json` and `figdata_extra.json` are written by
  `experiments/cpu/FD2_figdata.py` and `FD3_figdata.py` from the result folders (`figdata_extra.json` is
  cut down to the two sections the figure scripts read). The cells of Fig. 2 that Table 1 marks with a
  dagger are read from `figures/data/paper_tables.tex`, an extract of two tables of the paper.
- Fig. 5: `figures/data/sub_data.json` and `sub_tables.json` were filled by hand from the subspace reports
  and from the supplement tables named in the file. No script in the repository writes them. Rebuilding
  Fig. 5 therefore checks the drawing, not the numbers.
- `fig_objrest_llava.py` and `fig_supp_sufficiency.py` hold their values in the script. The first names
  its report. Panel (b) of the second holds the values printed in Supp. E.
- `fig_supp_levers.py` holds twelve bar heights that were read from the vector marks of an earlier
  figure. The underlying run is the lever factorial (`three_llava_models/H_unification.ipynb`,
  `report_unification_*`). The bar heights were not rechecked against those reports for this release.
- Eighteen supplement figures were first drawn in September by `three_llava_models/figures.ipynb` and
  `Q_concept_figures.ipynb`. For the paper they were set again in the paper's font by
  `figures/retypeset/`, which replays every vector mark of the original PDF unchanged. In one of them
  (`fig15_crossmodel`) two printed labels were changed from 0.97 and 0.91 to 0.98 and 0.92, the correctly
  rounded report values (0.975 and 0.915).
- Fig. 1 and three supplement figures show dataset images and quote dataset items. Their scripts and
  image crops are not in the repository. The three margins printed in Fig. 1 (2.55, 2.49, -1.63) equal
  item 389442e27f07 of the localized-edit table of LLaVA-NeXT.

## Paper 1

- Saved outputs exist for the item labels, head selection, head ablation, head scaling and the geometry of
  attended tokens. They are in `trust_what_they_can_discern/results/` and are rechecked by
  `analysis/heads_and_geometry.py`.
- No saved output was found for the dose curves, the probe AUC and its comparison with DINOv3, the
  38-property panel, or the attended-region results. The notebooks that compute them are included without
  outputs.
- An independent rerun of paper 1 on the same model was made in September 2026 with another library
  version (`report_dose_nextm7b.txt` and `rep_nextm7b/` under
  `believing_is_seeing/results/reports/three_llava_models/`). It prints the paper's value beside its own.

| Paper 1 result | Paper | September rerun |
|---|---|---|
| Saturation dose | 0.72 to 0.81, rho +0.97 | 0.718 to 0.805, rho +0.97 under the paper's scoring rule; rho +0.70 (p 0.19) under the margin rule |
| Blur dose | rho -0.94 | rho -0.94 under the paper's scoring rule, -0.99 under the margin rule |
| Noise dose | rho -0.94 | rho -0.35 under the paper's scoring rule, -0.93 under the margin rule |
| Probe AUC at layer 20 | 0.710 | 0.718 |
| Probe against DINOv3 | 0.710 against 0.600 | 0.718 against 0.615 |
| PCA-matched gap at 64 and 128 dimensions | +0.156 and +0.125 | +0.157 and +0.100 |
| Per-example decodability, r | +0.130 | +0.136 |
| Attended-region size, r | +0.174 | +0.150 |

- The published runs of paper 1 did not seed additive noise or random-token controls.
- The figure notebook in `trust_what_they_can_discern/figures/` reads the cached results, except the
  per-fold AUCs of Fig. 3b, which are typed in. The figures in the published paper were restyled after it;
  that last styling pass is not in this repository.
- The three examples of Fig. 1 were chosen with `figures/hero_picker.ipynb`, which ranks items by how
  concentrated the attention of the image heads is. They are not a random sample.
