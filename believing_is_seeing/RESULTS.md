# Where each result comes from

Notebooks are in `experiments/` (September notebooks in `experiments/three_llava_models/`, CPU scripts in
`experiments/cpu/`). Reports are in `results/reports/`: the reports of a November notebook are in the
folder of the same name, the reports of the September notebooks in `three_llava_models/`. The `report_P1r_*`
files of the November rerun are also in `three_llava_models/`.

"Recomputed" means the command runs on the files here and its output was compared with the paper for this
release. "Redrawn" means the figure is rebuilt from a data file and equals the paper's figure; whether a
script wrote that data file is in `../docs/provenance.md`.

## Main text

| Item | Entry point | Output it reads or writes | Status |
|---|---|---|---|
| Table 1, image-win rate, a, b | `analysis/additive_fit.py` (unit O, G, F of `X_arch.ipynb`; Qwen2.5-VL from `Q_qwen_pinned.ipynb`) | `results/per_item/outcomes_x_*`, `dose_x_*`, `outcomes_q_*`, `dose_q_*` | Recomputed |
| Table 1, crossing depth | `analysis/crossing_depth.py` (unit B) | `results/per_item/band_x_*` | Recomputed |
| Table 1, object minus rest | `analysis/object_vs_rest.py` (unit E) | `results/per_item/objrest_x_*` | Recomputed |
| Table 1, heads | `X_arch.ipynb` unit H | `X_arch/report_X_<model>*.txt` | Report |
| Table 2, effect size and enhancement | `cpu/util_rulecmp.py`, `cpu/R2A_cpu.py`, `cpu/R2A2_rule.py`, `X_arch.ipynb` unit N | `util/rulecmp.txt`, `util/report_R2A_cpu.txt`, `util/report_R2A2_rule.txt`, `X_arch/report_X_<model>_n.txt` | Report. `util_rulecmp.py` rerun on 13 of its grids |
| Table 3, photographs | `three_llava_models/J_naturalbench_instrument.ipynb`, `N_final_sweep.ipynb`, `P3_realphoto_lever_exit.ipynb`, `E_naturalbench_objects.ipynb` | `report_J_*`, `report_N_natural_*`, `report_P3_*`, `E_naturalbench_objects/report_E_objects_*` | Report |
| Fig. 1, conflict example | not included (shows a dataset image) | The three margins equal item 389442e27f07 of the localized-edit table | No |
| Fig. 2 and Fig. 4, two cues and the pathway | `figures/fig_cues_path.py` | `figures/data/figdata_main.json`, `figdata_extra.json` (from `cpu/FD2_figdata.py`, `cpu/FD3_figdata.py`), `figures/data/paper_tables.tex` | Redrawn |
| Fig. 3, object size | `figures/fig_sizedose.py` | `figures/data/figdata_main.json`, `figdata_extra.json` | Redrawn |
| Fig. 5, subspace removal | `figures/fig_subspace.py` | `figures/data/sub_data.json`, `sub_tables.json` (entered by hand from the reports and supplement tables) | Redrawn |

## Supplement

| Section | Notebooks | Reports |
|---|---|---|
| A Data and prompts | `three_llava_models/00_dataset_unify`, `D_00b_dataset_expand`, `01_outcomes_multimodel`, `01_outcomes_size_split`, `06_sam3_masks`, `06_sam3_masks_size` | `report_sam3_*`; item index in `data/conflicts_index.csv` |
| B Reproduction of prior results | `three_llava_models/02_heads_region`, `03_representation`, `04_dose` | `rep_nextm7b/rep_nextm7b_report.txt`, `report_dose_nextm7b.txt` |
| C Verification of interventions | `cpu/W4_passes.py`, `cpu/W4b_passes.py`, `cpu/W4c_passes.py`, `cpu/util_saved.py` | `util/report_W4_passes.txt`, `util/report_W4b_passes.txt`, `util/saved_checks.txt`. The report of `W4c_passes.py` is not included |
| D Band map, extended | `A_bandmap_agree`, `X_arch` units B, T, P, `cpu/BQ_donor.py`, `three_llava_models/B_sameimage_patch` | `A_bandmap_agree/report_A_bandmap_*`, `X_arch/report_X_<model>_t.txt`, `X_arch/report_BQ_donor.txt` |
| E Subspace construction and necessity | `B_subspace_controls`, `three_llava_models/H_unification`, `K_controls`, `cpu/U_basis_compare.py` | `B_subspace_controls/report_B_*`, `report_unification_*`, `report_K_necessity_*`, `report_K_dimsweep_*` |
| F Mediation and encoder analysis | `three_llava_models/05_mediation`, `G_encoderlaw_sizedose`, `13_interchange`, `13b_interchange_sweep` | `med_*/`, `report_encoderlaw_*` |
| G Attention steering and localized edits | `three_llava_models/07_steering`, `08_localized_edits`, `11_rsteer`, `A_localized_transfer`, `A_steer_transfer`, `02_heads_region_size_split`, `P1_mechanism_controls`; `P1r_mechanism_controls`, `T_text_identity`, `cpu/FD4_objrest.py` | `report_steer_*`, `report_localized_*`, `report_P1_*`, `report_P1r_*`, `T_text_identity/report_T_*` |
| H Additive fit of edit effects | `C_cuecomb_readout`, `C2_evidence_paraphrase`, `C5_manip`, `M_prior_manip`, `cpu/q_fit.py` | `C_cuecomb_readout*/`, `C2_evidence_paraphrase/`, `C5_manip/`, `M_prior_manip/` |
| I Cross-model alignment | `three_llava_models/I_writelayer_portable_predict`, `J_naturalbench_instrument`, `M_everything_remaining` | `report_J_crossmodel.txt`, `report_writelayer_*`, `report_portable.txt` |
| J Detector, calibration, early exit | `three_llava_models/03b_lasttoken_detector`, `09_detector`, `P3_realphoto_lever_exit`, `D_hygiene_pope` | `rep_*/rep_*_detector_report.txt`, `report_P3_earlyexit_*`, `D_hygiene_pope/` |
| K Benchmarks | `three_llava_models/10_benchmarks`, `10b_benchmarks`, `10c_benchmarks`, `C_10d_concept`, `G2_errdet_benchmarks`, `D_hygiene_pope` | `report_bench_*`, `report_bench10d_*`, `report_errdet_*`, `D_hygiene_pope/` |
| L Readout on NaturalBench | `three_llava_models/J_naturalbench_instrument`, `L_arbiter_union_baselines`, `N_final_sweep`, `P3_realphoto_lever_exit`, `E_naturalbench_objects`, `E_sam3_masks` | `report_J_*`, `report_naturalbench_*`, `report_N_natural_*`, `report_P3_lever_*`, `E_naturalbench_objects/` |
| M Architecture choices and controls | `Q_qwen_pinned`, `D_hygiene_pope`, `three_llava_models/12_qwen`, `P2_qwen_battery`, `E_crossattn`, `K_controls`, `L_arbiter_union_baselines` | `Q_qwen_pinned/report_Q_qwen25vl7b.txt`, `report_qwen_A.txt`, `report_llama32v_*`, `report_L_*` |
| N Qualitative examples | `three_llava_models/Q_concept_figures`; the script that set the three image figures is not included | image crops (not included) |
| P Further architectures | `X_arch` (all units), `S_stage_sweep`, `cpu/KQ_dial.py`, `cpu/RQ_rule.py`, `cpu/BQ_donor.py`, `cpu/R2C_heads.py`; restoration control: `analysis/restore_control.py` | `X_arch/report_X_<model>[_unit].txt`, `S_stage_sweep/`, `X_arch/report_KQ_dial.txt`, `X_arch/report_RQ_rule.txt` |
| Q Additive model against alternatives | `cpu/util_rulecmp.py`, `cpu/RQ_rule.py` | `util/rulecmp.txt`, `X_arch/report_RQ_rule.txt` |
| R Frontier API models | `FR_frontier`, `cpu/R2B_api.py` | `FR_frontier/report_FR_gpt61sol.txt`, `report_FR_sonnet55.txt`, `report_FR_gem4argon.txt` (`report_FR_gem31pro.txt` is a 126-call pilot), `util/report_R2B_api.txt` |
| S Further analyses of the main runs | `cpu/util_saved.py` | `util/saved_checks.txt` |
| Caption trace (generation) | `AT_arbtrace`, `three_llava_models/05b_generation`, `14_chair` | `AT_arbtrace/`, `report_gen_*`, `report_chair_*` |

The table is at the level of sections. The supplement has 86 tables and many share two-decimal values, so
a table-by-table map was not generated automatically.

## Supplement figures

| Figures | Entry point |
|---|---|
| `fig_objrest_llava`, `fig_supp_levers`, `fig_supp_sufficiency` | `figures/build.sh` |
| The eighteen figures listed in `figures/retypeset/run_all.py` | `python figures/retypeset/run_all.py`, from the September originals in `figures/retypeset/originals/` (drawn by `three_llava_models/figures.ipynb` and `Q_concept_figures.ipynb`) |
| `fig03_qualitative`, `fig_concept_examples`, `fig_naturalbench_pairs` | Not included: they show dataset images |
