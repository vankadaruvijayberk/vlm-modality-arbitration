# Experiments

The notebooks are the code as it was run on Google Colab, with outputs removed, paths renamed and
formatting normalized. They are research code: long cells, resumable loops and self-tests. The shared
library in `src/arbitration` is the short reference version of the scoring, the edits and the statistics.

Hardware is the runtime each notebook names in its header. "GPU" means the notebook does not name a
type; the GPU of those runs was not recorded (Colab A100 or L4).

All notebooks read and write under one root folder (`ROOT` in the first cell, `data/` for the September
runs, `data/runs/<notebook>/` for the November runs). The reports they printed are in
`../results/reports/`.

## Common protocol, eleven models and further checkpoints (November)

| File | What it does | Hardware |
|---|---|---|
| `X_arch.ipynb` | The common protocol for every open model: outcomes, dose grid and additive fit, band map, heads, object edits, enhancement and restoration, subspace. Units are listed in `../README.md` | GPU |
| `S_stage_sweep.ipynb` | The additive fit across training stages and post-training variants (InternVL3.5, MiMo-VL, Qwen3-VL) | GPU |
| `FR_frontier.ipynb` | Three API models: dose grid, additive fit, object crop | CPU and API keys |
| `AT_arbtrace.ipynb` | Per-token trace of the margin while a caption is generated (COCO images) | GPU |
| `Q_qwen_pinned.ipynb` | Qwen2.5-VL outcomes and dose grid under one pinned library version | GPU |
| `runner/colab_runner.ipynb` | Optional: runs job files from a queue folder, one after another | any |

Job files for `X_arch.ipynb`, `S_stage_sweep.ipynb` and `AT_arbtrace.ipynb` are in `../configs/jobs/`.

## Controls on the three LLaVA models (November)

| File | What it does | Hardware |
|---|---|---|
| `A_bandmap_agree.ipynb` | Band map on images that agree with the prior, beside the conflict band map | A100 |
| `B_subspace_controls.ipynb` | Subspace controls: a variance-matched subspace outside the top principal block, removal by dimension, image-token ablation, a prior subspace | A100 |
| `C_cuecomb_readout.ipynb` | Additive fit on the saved dose data, and the readout regression by depth band | CPU |
| `C2_evidence_paraphrase.ipynb` | Inputs for the second stage of the fit: per-item CLIP evidence and prior paraphrases | GPU |
| `C5_manip.ipynb` | Is the prior weight across items equal to the weight when the prior is moved within an item | CPU |
| `M_prior_manip.ipynb` | Moves the prior of an item with a text prefix | GPU |
| `D_hygiene_pope.ipynb` | Clustered intervals and label-shuffle nulls for the headline numbers, probe checks, early-exit baselines, POPE without the image | CPU |
| `E_naturalbench_objects.ipynb` | Object-only against rest-only edits on NaturalBench photographs | GPU |
| `E_sam3_masks.ipynb` | SAM3 masks for those photographs | T4 |
| `T_text_identity.ipynb` | Are the heads found on image conflicts the heads used when the conflicting evidence is a text premise | GPU |
| `P1r_mechanism_controls.ipynb` | Rerun of the mechanism controls of `three_llava_models/P1_mechanism_controls.ipynb`. `RUN_TAGS` selects the model. The BakLLaVA run used a copy that differs in four cells and is not included | A100 |

## CPU analyses of saved outputs (`cpu/`)

Each script reads result files under the root folder and was written to run in Colab with Drive
mounted, with its parameters set as global variables by the job runner. `run_local.py` does the same on
the tables in `../results/per_item/`:

```bash
python run_local.py RQ_rule ONLY=     # every dose grid in the repository
python run_local.py util_rulecmp
cd ../../results/per_item && python ../../experiments/cpu/q_fit.py
```

These three were rerun this way for the release. The other scripts need result files that are not in the
repository.

| File | What it does |
|---|---|
| `RQ_rule.py` | The additive model on every cell of every dose grid: gain over the prior alone, interaction term |
| `util_rulecmp.py` | The additive model against alternative rules |
| `R2A_cpu.py`, `R2A2_rule.py` | Additive-model rows for LLaVA-NeXT and Qwen2.5-VL, and what the object crop changes |
| `R2B_api.py` | Sensitivity of the API fits to replies that match neither answer set |
| `R2C_heads.py` | Depth of the heads ranked by estimated ablation effect, against the crossing depth |
| `q_fit.py` | Additive fit for Qwen2.5-VL on its pinned run |
| `KQ_dial.py` | Head scaling with paired intervals |
| `BQ_donor.py` | Band map with a blurred or noisy donor against the grayscale donor |
| `U_basis_compare.py` | Principal angles between subspace bases from two code paths |
| `W4_passes.py`, `W4b_passes.py`, `W4c_passes.py` | Per-item agreement of the clean margin across earlier passes |
| `util_saved.py` | Readout against text-only baselines, object edits as decisions, band map split by outcome |
| `FD2_figdata.py`, `FD3_figdata.py`, `FD4_objrest.py` | Collect the figure data in `../figures/data/` |

## September runs on three LLaVA models (`three_llava_models/`)

LLaVA-NeXT, LLaVA-1.5 and BakLLaVA, with Qwen2.5-VL and Llama-3.2 added in some notebooks. The supplement
of the paper reports these results in Supp. A to O. The notebooks were built one from another, so several
share long cells of helper functions (`P1_mechanism_controls`, `P3_realphoto_lever_exit`, `N_final_sweep`,
`M_everything_remaining` and `Q_concept_figures` most of all).

| File | What it does | Hardware |
|---|---|---|
| `00_dataset_unify.ipynb` | Builds the conflict table from WHOOPS-AHA, Visual CounterFact and ViLP | CPU |
| `D_00b_dataset_expand.ipynb` | Adds the Visual CounterFact size split | CPU |
| `01_outcomes_multimodel.ipynb`, `01_outcomes_size_split.ipynb` | Scores every item with and without the image | A100 |
| `02_heads_region.ipynb`, `02_heads_region_size_split.ipynb` | Head selection and the attended region | A100 |
| `03_representation.ipynb` | Layer sweep, probe against an external encoder, geometry | A100 |
| `03b_lasttoken_detector.ipynb`, `09_detector.ipynb` | Detector of the outcome before generation | GPU, CPU |
| `04_dose.ipynb` | Dose sweeps of nine edit families | A100 |
| `05_mediation.ipynb` | Mediation of the edit effects by discernibility | A100 |
| `05b_generation.ipynb` | Agreement of the next-token outcome with free generation | GPU |
| `06_sam3_masks.ipynb`, `06_sam3_masks_size.ipynb` | Object masks with SAM3 | A100 |
| `07_steering.ipynb`, `11_rsteer.ipynb` | Steering attention onto the object, and steering representations | A100, GPU |
| `08_localized_edits.ipynb` | Edits on the object against edits on the rest | GPU |
| `10_benchmarks.ipynb`, `10b_benchmarks.ipynb`, `10c_benchmarks.ipynb`, `C_10d_concept.ipynb` | Gated steering on POPE, HallusionBench and MME, four successive versions | A100 |
| `12_qwen.ipynb`, `P2_qwen_battery.ipynb` | Qwen2.5-VL: outcomes, object edits, size dose, band map | A100 |
| `13_interchange.ipynb`, `13b_interchange_sweep.ipynb` | Interchange interventions on the subspace | GPU |
| `14_chair.ipynb` | CHAIR captioning with attention steering | GPU |
| `A_localized_transfer.ipynb`, `A_steer_transfer.ipynb` | Localized edits and steering on ViLP and Visual CounterFact. The runs on the size split used copies of these two notebooks with the source changed (six lines) | GPU, A100 |
| `B_sameimage_patch.ipynb` | Patching the residuals of an edited copy of the same image | GPU |
| `E_crossattn.ipynb` | Llama-3.2-Vision: outcomes, cross-attention heads | A100 |
| `G_encoderlaw_sizedose.ipynb` | Encoder-only object change, and the object-size dose | GPU |
| `G2_errdet_benchmarks.ipynb` | Error detection on benchmarks with the mid-depth margin | GPU |
| `H_unification.ipynb` | Every lever on the same conflicts, projections onto the shared subspaces | CPU and GPU |
| `I_writelayer_portable_predict.ipynb` | Where the direction is written, transfer across models, prediction on other sources | GPU |
| `J_naturalbench_instrument.ipynb` | The readout on NaturalBench photographs | GPU |
| `K_controls.ipynb`, `L_arbiter_union_baselines.ipynb`, `M_everything_remaining.ipynb`, `N_final_sweep.ipynb` | Control experiments: subspace necessity, dimension sweeps, readout baselines, prior direction | GPU, A100 |
| `P1_mechanism_controls.ipynb` | Injection components, head necessity with random-head controls, matched-region edits | A100 |
| `P3_realphoto_lever_exit.ipynb` | Injection of the prior direction on photographs, and early exit | A100 |
| `figures.ipynb`, `Q_concept_figures.ipynb` | The September figures (originals of the re-typeset supplement figures) | CPU, A100 |
