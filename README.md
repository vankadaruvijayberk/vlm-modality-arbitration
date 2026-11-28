# How vision-language models weigh an image against their prior

Code and results for two papers by Vijay Vankadaru and Vasha DuTell (University of California, Berkeley).

1. **Vision-Language Models Trust What They Can Discern: Image and Representational Properties Governing Modality Arbitration.**
   Explainable Computer Vision Workshop (eXCV) at ECCV 2026, Proceedings Track. Springer, in press.
   Folder: `trust_what_they_can_discern/`. PDF: `papers/trust_what_they_can_discern.pdf`.
2. **Believing Is Seeing: How Vision-Language Models Decide to Believe an Image.**
   Under review. Preprint page: https://vijay-vankadaru.github.io/believing-is-seeing/.
   Folder: `believing_is_seeing/`. PDF: `papers/believing_is_seeing.pdf`.

The second paper extends the first. `src/arbitration` is a short reference implementation of the
measurement both papers use (scoring, image edits, bootstrap, band map, additive model). The analysis
scripts and the tests use it. The experiment notebooks carry their own copies of the same functions.

## Where to start

| If you want | Read |
|---|---|
| The findings in two paragraphs | [What the papers found](#what-the-papers-found) |
| Every experiment with its outcome, including what failed | [`docs/experiments.md`](docs/experiments.md) |
| The tests whose criteria were fixed in advance, and how each came out | [`docs/prespecified_tests.md`](docs/prespecified_tests.md) |
| The original research question and how the plan changed | [`docs/research_plan.md`](docs/research_plan.md) |
| Which notebook and report each table and figure comes from | [`believing_is_seeing/RESULTS.md`](believing_is_seeing/RESULTS.md) |
| What was rerun for this release and what could not be checked | [`docs/provenance.md`](docs/provenance.md) |
| The papers | [`papers/`](papers/) |

## What the papers found

**Trust What They Can Discern.** We show LLaVA-NeXT images that contradict what it expects, for example a
boy holding a cigarette where the text alone suggests a toy. On 435 such conflicts the model sides with the
image 334 times. Raising saturation raises that rate, blur and noise lower it, and edits that change only
the overall appearance leave it flat. The outcome can be decoded from the model's own layer-20
representation of the attended image tokens (AUC 0.71), better than from DINOv3 features of the same
image. Of 38 image and attention properties, the ones that track the outcome describe how well the model
can discern the conflicting content.

**Believing Is Seeing.** We follow one quantity, the margin between the answer the image supports and the
answer the prior supports, through eleven open models from eight architectures. Two cues add up in the
decision: how clear the image is at the size the model sees it, and how strong the prior is for that
item. The image's side comes from the contradicting object: degrading the object changes the decision,
degrading an equal area elsewhere does not, and restoring the object alone on a blurred image brings
back 10 to 35 points of image wins. Inside the model the object's evidence moves from the image tokens
to the answer position at a depth that is characteristic of each architecture (0.53 to 0.74 of the
layers), where a small set of attention heads (twenty per model) writes it into the answer. Removing
those heads reverses up to a quarter of the image wins, more than removing random heads of the same
layers. Amplifying them wins back only 12 to 33% of the overridden images.

![Weights of the two cues and the effect of object edits, per model](docs/figures/fig_cues.png)

*Paper 2, Fig. 2.* (a, b) Weights of the additive model for image precision and prior strength, with
intervals, on eleven open and three API models. (c) Margin shift from graying the object, the rest of the
image, or a same-size region elsewhere. (d) Object minus rest under gray, blur and noise. (e) Change in
image-win rate ("vision-win" in the papers) under blur and noise, at the model's input size (solid) and on the full-size image (dashed).

![Band map on nine models, ordered by crossing depth](docs/figures/fig_path.png)

*Paper 2, Fig. 4.* Each curve is the share of the gray edit's effect reproduced by patching a grayscale
copy's activations into the clean run in one band of layers, at the image positions (blue) or at the
answer position (black). Dotted: items where image and prior agree. Vertical line: crossing depth. Bottom
row: how well the decision can be read at each depth (AUROC).

Both figures are rebuilt from the data in this repository by `bash believing_is_seeing/figures/build.sh`.

## Layout

```
src/arbitration/               shared library: scoring, image edits, bootstrap, band map, additive model
tests/                         unit tests, and tests that rerun the tables below against the papers
trust_what_they_can_discern/   paper 1: notebooks, figure code, result tables, one analysis script
believing_is_seeing/           paper 2: notebooks, job configs, analysis scripts, figure code, results
papers/                        the two PDFs
docs/data.md                   data sources, licenses, and where the large files come from
docs/provenance.md             what was rerun for this release, and numbers without a saved output
docs/experiments.md            every experiment of both papers with its outcome
docs/prespecified_tests.md     paper 2: the tests with criteria fixed in advance, and their outcomes
docs/research_plan.md          the original research question and how the plan changed
docs/figures/                  the two figures shown in this README
```

## Install

Python 3.12 or later (the pinned versions in `requirements.txt` need it). The analysis scripts, the figure scripts and the tests run on a laptop CPU.

```bash
git clone https://github.com/vankadaruvijayberk/vlm-modality-arbitration.git
cd vlm-modality-arbitration
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

`pytest` takes about ten seconds. It runs the unit tests of the library and then reruns the tables listed
below, comparing every recomputed value with the value in the paper.

## Reproduce the tables and figures

These run from the files in this repository. Each script prints its own value beside the paper's and
writes a CSV.

| Result | Command | Output |
|---|---|---|
| Paper 2, Table 1: image-win rate and weights a, b (eleven models) | `python believing_is_seeing/analysis/additive_fit.py` | `believing_is_seeing/results/tables/table1_additive_fit.csv` |
| Paper 2, Table 1: crossing depth | `python believing_is_seeing/analysis/crossing_depth.py` | `.../table1_crossing_depth.csv` |
| Paper 2, Table 1: object minus rest | `python believing_is_seeing/analysis/object_vs_rest.py` | `.../table1_object_vs_rest.csv` |
| Paper 2, restoration control (nine models) | `python believing_is_seeing/analysis/restore_control.py` | `.../restore_control.csv` |
| Paper 2, Figs. 2 to 5 and three supplement figures | `bash believing_is_seeing/figures/build.sh` | `believing_is_seeing/figures/out/` |
| Paper 2, eighteen supplement figures | `python believing_is_seeing/figures/retypeset/run_all.py` | `out/` in the current folder |
| Paper 2, two of the CPU analyses as they were run | `python believing_is_seeing/experiments/cpu/run_local.py RQ_rule ONLY=` (also `util_rulecmp`) | a temporary folder, printed at the end |
| Paper 1, head selection, ablation, scaling, geometry | `python trust_what_they_can_discern/analysis/heads_and_geometry.py` | `trust_what_they_can_discern/results/geometry_k40.csv` |

Every other table comes from a GPU notebook. Its printed output is saved under
`believing_is_seeing/results/reports/`, and `believing_is_seeing/RESULTS.md` maps each table and figure
to its notebook and report file. The READMEs of the two paper folders say how to rerun a notebook.

The figure scripts need the Inter font and stop with an error if it is missing.

## What was rerun for this release

The CPU analyses above were rerun from the saved per-item tables and match the papers. One bootstrap
bound of one model differs by 0.01. No GPU experiment was rerun for this release: the reports are the
output of the original runs. `docs/provenance.md` lists this in detail, together with the numbers in the
papers that have no saved output.

## Data

The conflict images come from WHOOPS, ViLP, Visual CounterFact and NaturalBench. Their licenses do not all
allow redistribution, so this repository contains no images and no table of prompts or answer sets. It
contains the item index, the notebooks that build the conflict set from the upstream datasets, and our
per-item measurements. See `docs/data.md`.

Model weights, activation caches and other large files are not in git. `docs/data.md` says which
checkpoint each experiment loads and which notebook writes each cache.

## Hardware and seeds

- GPU notebooks ran on Google Colab. Most notebooks name their runtime in the first cell (an A100 for
  most, a T4 for the mask notebooks). Where a notebook names none, the GPU type of the run was not
  recorded. Precision is set per job with `X_DTYPE` (bfloat16 unless the job file says otherwise).
- Paper 2: additive noise is seeded per item and level (`arbitration.edits.noise_seed`), bootstrap
  resampling uses seed 0, the train and test split of the additive model uses seed 42, and random
  controls are seeded inside the notebooks.
- Paper 1: the published runs did not seed the additive noise or the random-token controls. The
  notebooks here set seed 0 at the top, so a rerun is repeatable but will not reproduce those draws
  exactly.
- Library versions: `requirements.txt` for the CPU code. The common protocol of paper 2 (`X_arch.ipynb`)
  pins `transformers` 4.57.6 and its reports record the version. The September notebooks accept
  `transformers` from 4.46 up to, not including, 5, and some ran on the Colab default of the day. Paper 1
  pins 4.51.1.

## Cite

```bibtex
@inproceedings{vankadaru2026trust,
  title     = {Vision-Language Models Trust What They Can Discern: Image and Representational
               Properties Governing Modality Arbitration},
  author    = {Vankadaru, Vijay and DuTell, Vasha},
  booktitle = {Explainable Computer Vision Workshop (eXCV) at ECCV 2026, Proceedings Track},
  publisher = {Springer},
  year      = {2026},
  note      = {In press}
}

@misc{vankadaru2026believing,
  title  = {Believing Is Seeing: How Vision-Language Models Decide to Believe an Image},
  author = {Vankadaru, Vijay and DuTell, Vasha},
  year   = {2026},
  note   = {Under review}
}
```

## License and contact

Code: MIT, see `LICENSE`. The license does not cover the two PDFs or any upstream dataset.

Questions: vankadaruvijay@berkeley.edu
