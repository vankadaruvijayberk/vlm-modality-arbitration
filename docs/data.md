# Data

## What is in this repository

| Path | Content |
|---|---|
| `believing_is_seeing/data/conflicts_index.csv` | The 2,320 conflict items: `uid`, source, stratum, conflict type, image file name, and the key of the item in its upstream dataset (an index or question id; for Visual CounterFact the object name) |
| `believing_is_seeing/results/per_item/` | Per-item measurements of the common protocol (62 tables): outcomes, dose grids, band maps, object edits and the restoration control for the eleven models of Table 1 and one further checkpoint |
| `believing_is_seeing/results/reports/` | The text reports printed by the experiment notebooks (420 files) |
| `trust_what_they_can_discern/results/` | Paper 1: item labels, head sets, head ablation and scaling, geometry tables |

No image is in the repository, and no table of prompts or answer sets. The two columns of the outcome
tables that held the best-scoring answer word of each item were removed; the token ids (`fact_tok`,
`cofa_tok`) remain. Report files and notebook comments quote single words or items as examples.

In the index, `uid` is a 12-character hash for three sources and `vcf_size_<n>` for the size split. Two
items share one image file, so there are 2,319 distinct files for 2,320 items.

## Sources and licenses

Licenses as stated by each source on November 27, 2026.

| Source | Used for | License stated by the source | Redistributed here |
|---|---|---|---|
| WHOOPS (`nlphuji/whoops`) | Origin of the WHOOPS-AHA images | Custom license agreement: non-commercial research use, at most 100 images may be reproduced in publications, no other redistribution, no derivative works | No |
| WHOOPS-AHA (`francescortu/whoops-aha`) | 500 conflicts (both papers) | None stated on the dataset card | No |
| ViLP (`ViLP/ViLP`) | 600 conflicts | ODC-By | No |
| Visual CounterFact (`mgolov/Visual-Counterfact`) | 493 color conflicts and 727 size conflicts | None stated on the dataset card | No |
| NaturalBench (`BaiqiL/NaturalBench`) | Photographs for the readout and the object edits | Apache-2.0 on the card. The images were collected from Flickr30k, DOCCI and XM3600, whose terms the card does not restate | No |
| COCO val2014 | 500 images for the caption trace and CHAIR | Not rechecked for this release | No |
| POPE, HallusionBench, MME | Benchmarks in Supp. K | Not checked. Nothing from them is in the repository | No |

Because at least one source forbids redistribution and two state no license, the images are left out for
every source and the repository ships the scripts and the index instead.

Links: [WHOOPS license agreement](https://huggingface.co/datasets/nlphuji/whoops/blob/38e6446eec3c78dcd591d324dffcc0f451cb7d63/license_agreement.txt),
[WHOOPS-AHA](https://huggingface.co/datasets/francescortu/whoops-aha),
[ViLP](https://huggingface.co/datasets/ViLP/ViLP),
[Visual CounterFact](https://huggingface.co/datasets/mgolov/Visual-Counterfact),
[NaturalBench](https://huggingface.co/datasets/BaiqiL/NaturalBench/blob/main/README.md).

## Rebuilding the conflict set

1. `believing_is_seeing/experiments/three_llava_models/00_dataset_unify.ipynb` loads WHOOPS-AHA, Visual
   CounterFact and ViLP from the Hugging Face hub, writes `data/conflicts_v0.parquet` and stages the images
   under `data/images/`. It also reads the label file of paper 1 (`cache/phase2_labels.pkl`, written by
   `trust_what_they_can_discern/experiments/01_heads_and_geometry.ipynb`).
2. `D_00b_dataset_expand.ipynb` adds the Visual CounterFact size split and writes `conflicts_v1.parquet`.
3. `06_sam3_masks.ipynb` and `06_sam3_masks_size.ipynb` segment the contradicting object with SAM3 and write
   `sam3_masks.parquet`.

`conflicts_index.csv` lets you check a rebuilt table against ours: the `uid` and the upstream key of every
item must match. WHOOPS requires accepting its license on the hub before download.

## Large files that are not in git

The notebooks read and write one folder, `vlm-geometry-arbitration/` on Google Drive, mounted at
`/content/drive/MyDrive/`. To use another location, set `ROOT` (paper 2) or `CACHE_DIR` (paper 1) near
the top of a notebook.

| Folder under the root | Written by | Size in our runs |
|---|---|---|
| `cache/` | Paper 1 notebooks (`trust_what_they_can_discern/experiments/`) | about 17 GB of image-token representations |
| `data/images/`, `data/sam3_masks.parquet` | The three steps above | the conflict images and one mask table |
| `data/*.parquet`, `data/*.txt` | Paper 2 notebooks in `experiments/three_llava_models/` | 264 MB |
| `data/runs/X_arch/` | `experiments/X_arch.ipynb`, one job file per run | 2.2 GB, mostly subspace bases (`.npz`) |
| `data/runs/B_subspace_controls/` | `experiments/B_subspace_controls.ipynb` | 2.2 GB |
| `data/runs/<name>/` | The notebook of the same name | under 40 MB each |

Model weights are downloaded from the Hugging Face hub by the notebooks. The checkpoints of the eleven
models of Table 1 are listed in `believing_is_seeing/configs/models.json`. The further checkpoints
(Gemma-3 4B and 27B, LLaVA-1.5-13B, InstructBLIP-13B, LFM2-VL-1.6B, Idefics2-8B-chatty, InternVL3.5-8B and
its training stages, MiMo-VL-7B SFT and RL, Qwen3-VL-8B) are named in the job files under
`believing_is_seeing/configs/jobs/`. Gated checkpoints need a Hugging Face token in the `HF_TOKEN` Colab
secret.

The API experiments (`experiments/FR_frontier.ipynb`) read `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and
`GOOGLE_API_KEY` from Colab secrets. No key is stored in a notebook or a result file.
