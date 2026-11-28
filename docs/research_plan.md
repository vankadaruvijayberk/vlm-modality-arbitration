# Research question and plan

This page records where the project started and how the plan changed. The quotations are from the project
plan as revised on June 1, 2026, before the first paper was submitted. The quoted sections are those of
the original plan.

## The question

> Which geometric properties of post-connector visual representations, if any, predict modality
> arbitration outcomes in VLMs on cross-modal conflict inputs, and do interventions on those properties
> causally shift arbitration outcomes?

> Working hypothesis. Modality arbitration outcomes are sensitive to specific geometric properties of
> post-connector visual representations beyond linear decodability of attribute information.

> Null hypothesis worth testing. Modality arbitration outcomes are insensitive to geometric variation in
> post-connector representations across the metrics tested. This finding is itself informative because
> it constrains theories of what the arbitration mechanism is doing.

The starting point was prior work that had located attention heads deciding between an image and the
model's prior, and work showing that the visual evidence is still encoded when the prior wins. Neither
said which property of the attended content decides the outcome.

## Stage 1: the first paper

That revision widened the plan. Geometry of the representation became one of eight
families of properties (38 in all), each measured on the whole image, on the region the heads attend
to, or on the representation of that region.

What came out (*Trust What They Can Discern*, one model):

- Edits of the image move the outcome in a graded way: saturation up, blur and noise down. These are the
  paper's causal tests.
- The outcome can be decoded from the model's own layer-20 representation of the attended tokens (AUC
  0.71), better than from an external encoder given the same image (0.69 against 0.62 on matched folds).
- After correction within each family, three properties predict the outcome: overlap with the concept
  direction, a decodability score, and the size of the attended region.
- Separation from the language prior, which the plan listed as a candidate, does not predict the outcome.
  Texture and depth statistics do not either.
- A saliency map was the first choice for the region of interest. It did not find the region the heads
  attend to (median overlap 0.016), so the region was taken from the model's attention.

The paper closed by proposing cue combination as an explanation: the model weighs the image by how well
it can discern the conflicting content. It did not test that explanation.

## Stage 2: the second paper

The plan named the next step:

> Stage 2 extends the metric panel and predictive analysis across architecturally distinct VLM families:
> connector with self-attention (LLaVA, Qwen2.5-VL), Q-Former-based (BLIP-2), and cross-attention adapter
> (LLaMA 3.2 Vision). The Stage 2 question is whether the metric ranking from Stage 1 generalizes across
> fusion architectures, and if not, which architectures rely on which geometric properties.

*Believing Is Seeing* kept the comparison across architectures and changed the method. It does not carry
the 38 properties to other models. It follows one quantity, the margin between the image's answer and
the prior's answer, from the input pixels to the output, and tests the cue-combination explanation
directly:

- eleven open models from eight architectures, including a Q-Former model and a cross-attention model as
  planned, twelve further checkpoints and three API models;
- two cues in one fitted model (clarity of the image, strength of the prior);
- edits confined to the contradicting object;
- patching by layer to find where the evidence reaches the answer, then interventions on heads and on a
  subspace of the image tokens.

## The analysis plan of the second paper

Criteria for 19 tests were fixed before the runs they apply to: ten in the analysis plan before any
experiment, nine during the study with the time recorded. Two were met on every model, seven failed,
seven were mixed across models and three could not be completed. Four further predictions of the plan did
not hold. [`prespecified_tests.md`](prespecified_tests.md) lists every criterion with its outcome.

Predictions that failed, and what the paper says about them:

- Enhancing the object (sharpening, contrast) was predicted to raise the image-win rate. It does not, on
  any of nine models. The paper concludes that preprocessing the input is unlikely to correct prior
  override.
- The prior weight within an item was predicted to equal the weight between items. It is 1.7 to 3.0
  times larger. The paper reports both and lists the difference among its limitations.
- The object was predicted to outweigh the rest of the image on natural photographs. It does not, and the
  paper states that the object's advantage does not carry over to photographs.

## Where to read more

- [`experiments.md`](experiments.md): every experiment of both papers with its outcome and code.
- [`provenance.md`](provenance.md): what was rerun for this release and what has no saved output.
- [`../papers/`](../papers/): the two papers.
