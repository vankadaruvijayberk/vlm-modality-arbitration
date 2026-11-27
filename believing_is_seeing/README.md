# Believing Is Seeing: How Vision-Language Models Decide to Believe an Image

Vijay Vankadaru and Vasha DuTell. Under review. PDF: `../papers/believing_is_seeing.pdf`.

## The measurement

A conflict item is an image that contradicts what the model expects, with two answer sets: the answers
the image supports and the answers the prior supports. The margin is the score of the image set minus
the score of the prior set at the answer position, and the image wins when the margin is positive
(`src/arbitration/scoring.py`). Every experiment moves this margin: by editing the pixels, by patching
activations at a depth, or by removing or scaling attention heads.

## Folders

| Folder | Content |
|---|---|
| `analysis/` | CPU scripts that recompute Table 1 and the restoration control from `results/per_item/` and print each value beside the paper's |
| `experiments/` | The GPU notebooks as they were run, and the CPU analyses that ran on their outputs. `experiments/README.md` lists every file |
| `configs/models.json` | The eleven models of Table 1: checkpoint, image route, result tables |
| `configs/jobs/` | One job file per run of the common protocol: notebook, parameters, output folder |
| `figures/` | Figure scripts, the data they plot, and the figure PDFs of the paper |
| `data/` | The index of the 2,320 conflict items. No images, see `../docs/data.md` |
| `results/per_item/` | Per-item tables of the common protocol |
| `results/reports/` | Text reports printed by the notebooks. `three_llava_models/` holds the September runs, the other folders are named after their notebook |
| `results/tables/` | CSVs written by `analysis/` |

`RESULTS.md` maps every table and figure of the paper to its notebook and report.

## Recompute Table 1 and the restoration control

From the repository root, after `pip install -e .`:

```bash
python believing_is_seeing/analysis/additive_fit.py      # image-win rate, a, b
python believing_is_seeing/analysis/crossing_depth.py    # crossing depth
python believing_is_seeing/analysis/object_vs_rest.py    # object minus rest
python believing_is_seeing/analysis/restore_control.py   # restoring a region of a blurred image
```

## Rebuild the figures

```bash
bash believing_is_seeing/figures/build.sh                       # Figs. 2 to 5, three supplement figures
python believing_is_seeing/figures/retypeset/run_all.py         # eighteen supplement figures
```

The first writes to `figures/out/`, the second to `out/` in the current folder. Both need the Inter font.
`figures/pdf/` holds the figures as they are in the paper, without the four that show dataset images.
`../docs/provenance.md` says which figure data come from scripts and which were entered by hand.

## Rerun an experiment on a GPU

The common protocol is one notebook, `experiments/X_arch.ipynb`. It runs any of the supported models
through one adapter and is organized in units that a job selects with `RUN_UNITS`.

| Unit | What it measures | Paper |
|---|---|---|
| O | Text-only and clean-image scores of every conflict item | Sec. 3 |
| R | Reproduction check on the first items | Supp. B |
| G, F | Blur and noise dose grid, and the additive fit | Sec. 4 |
| B, T | Band map: a grayscale copy patched into the clean run by depth band, at the image positions and at the answer position. T adds a third site | Sec. 6 |
| P | Band map with a paired image as donor (ViLP) | Sec. 6, Supp. D |
| H, K | Heads: selection, mean ablation against layer-matched random sets, scaling | Sec. 6 |
| E | Object against the rest of the image under gray, blur and noise | Sec. 5 |
| N | Object-only enhancement and crops. With `N_BASE` the image is degraded first and the clean pixels are restored in a region | Sec. 5, Supp. P |
| S | Image-token subspace: sufficiency and removal | Sec. 7 |

To run one model:

1. Build the conflict set and the masks (`../docs/data.md`).
2. Open `experiments/X_arch.ipynb` in Colab on an A100 runtime.
3. Add a cell above the config cell and define the `parameters` of a job file there as Python variables,
   for example those of `configs/jobs/PC_llava15.json` (`MODEL_TAG = 'llava15_x'`, `RUN_UNITS = ['O', 'N']`
   and so on; JSON `true` is `True`). The config cell keeps any value that is already defined.
4. Run all cells. The notebook resumes from its own output files after a disconnect and writes
   `report_X_<model>.txt` and the per-item tables to `data/runs/X_arch/`.

`experiments/runner/colab_runner.ipynb` runs job files from a queue folder without attention. It is how
the runs in the paper were made, and it is optional.

Gated checkpoints need `HF_TOKEN` in Colab secrets. The API notebook needs the provider keys in Colab
secrets. Keys are read from the environment and never written to disk.

## Naming

Words. The paper's terms on the left, the names in notebooks, reports and tables on the right.

| Paper | Code and reports |
|---|---|
| image wins | `vision_win`, `win_maxsum` |
| answer the image supports, answer the prior supports | `cofa` (counterfactual), `fact` (factual). Paper 1 writes `cfact` |
| additive model | "the rule", "cue combination" |
| clarity | `logtau`, "precision" |
| prior strength | `pi`, `prior`; minus the text-only margin |
| crossing depth | "crossing", "handoff" |

Model tags. `llava15_x` is LLaVA-1.5 under the common protocol. A suffix gives a variant of the run:
`_d336` applies blur and noise at the model's input size of 336 pixels, `_a262144` fixes the image area
for Emu3, `_vilp` fits on ViLP, `_blur8` and `_noise60` name the donor of a band map, `_baseblur8` is the
restoration control on a baseline of blur radius 8, `_l32` sets the number of depth bands.

Job files. The prefix says what the job adds: `X_` runs the units listed in the file, `V_` the dose grid
on ViLP, `BD_` a band map with a blurred or noisy donor, `K_` head scaling, `N_` enhancement and crops,
`PC_` the restoration control, `S_` the stage sweep, `AT_` the caption trace, `B_` the subspace controls,
`FR_` the API models.

Reports of `X_arch.ipynb`. `report_X_<tag>.txt` is the full report of a model. A job that runs only some
units adds their lowercase letters (`_h`, `_e`, `_hp`, `_et`); an `x` after `h` or `k` marks
cross-attention heads and a `g` gradient-based head selection. Unit S adds its own tag (`_sf32` float32,
`_sbf16` bfloat16, `_ssdpa` another attention implementation, `_sk384` 384 dimensions).

Other report folders. `B_subspace_controls/f32*` are float32 reruns of parts of that notebook.
`C_cuecomb_readout_s2_*` are second-stage variants of the additive fit. The reports of
`P1r_mechanism_controls.ipynb` are in `three_llava_models/` beside those of the September notebook it
reruns.

Table prefixes in `results/per_item/`: see the README there.

In notebook comments, "the sprint" means the September runs on the three LLaVA models, and "the brief"
and "pipeline notes" mean the analysis plan written before the November runs. Its pre-specified tests
and their outcomes are in Supp. O of the paper.
