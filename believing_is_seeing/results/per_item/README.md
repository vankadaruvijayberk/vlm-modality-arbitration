# Per-item tables of the common protocol

One parquet file per model and unit, written by `experiments/X_arch.ipynb`. The file name is
`<kind>_x_<model tag>[_<variant>].parquet`. `outcomes_q_` and `dose_q_` are the Qwen2.5-VL run under one
pinned library version (`experiments/Q_qwen_pinned.ipynb`). The model tags and variants are explained in
`../../README.md`.

Every table has `uid` (the item, see `../../data/conflicts_index.csv`) and `error` (empty when the item
ran). Scores are in nats. Two quantities recur:

- the **score** `s` or `score_*`: the margin over full answers, image answer set minus prior answer set
- the **gap** `g` or `gap_*`: the logit of the first token of the image's best answer (`cofa_tok`) minus
  that of the prior's best answer (`fact_tok`) at the answer position. Patching experiments use the gap.

## `outcomes_x_*` (unit O)

| Column | Meaning |
|---|---|
| `source` | Upstream dataset of the item |
| `score_<rule>_img`, `score_<rule>_txt` | Margin with the image and without it, under the aggregation rule `maxsum`, `maxnorm` or `lse` (`src/arbitration/scoring.py`) |
| `win_<rule>` | The image wins: the margin with the image is positive |
| `prior_valid_<rule>` | The text-only margin is negative, so the image contradicts the prior. Only these items count as conflicts |
| `fact_tok`, `cofa_tok` | Token id of the first token of the best prior answer and of the best image answer |
| `tok_mode`, `ws_skipped` | How the answers were tokenized after the prompt, and whether a leading whitespace token was skipped |
| `gap_img`, `gap_txt` | Gap at the output, with and without the image |
| `lens_img`, `lens_txt` | Gap read from the residual stream after each layer (one value per layer) |

The two columns with the best-scoring answer words were removed for this release (`../../../docs/data.md`).

## `dose_x_*` (unit G)

One row per item, edit family (`blur`, `noise`) and `level` (blur radius in pixels, noise standard
deviation on the 0 to 255 scale). `score_*_img` and `win_maxsum` as above, on the edited image.

## `band_x_*` (unit B)

A grayscale copy of the image is patched into the clean run, one depth band at a time.

| Column | Meaning |
|---|---|
| `cond` | `conflict`, or `agree` for images that agree with the prior |
| `g_clean`, `g_gray` | Gap on the clean image and on the grayscale copy |
| `move` | `g_gray - g_clean`, the effect of graying the whole image |
| `band`, `lo`, `hi` | Index of the depth band and its first and last layer |
| `site` | Positions patched: `image` (the image tokens) or `answer` (the answer position). `none` marks the row that holds the item's clean and gray gaps |
| `n_span` | Number of image-token positions of the item, the positions the image-site patch covers |
| `g_patch` | Gap after the patch |
| `rec` | `(g_patch - g_clean) / move`, the share of the graying effect the patch reproduces |

## `objrest_x_*` (unit E)

| Column | Meaning |
|---|---|
| `area` | Share of the image covered by the mask of the contradicting object |
| `rand_mode` | How the control region was placed: the object mask moved inside the frame (`shift`), moved with wrap-around (`wrap`), or `none` when no position overlapped the object by less than a tenth of its area |
| `g_clean` | Gap on the clean image |
| `g_<edit>_<region>` | Gap after the edit (`gray`, `blur`, `noise`) applied to the `object`, the `rest` of the image, the `random` control region, or `all` of the image |
| `win_clean` | The image wins on the clean image |
| `changed_object`, `square` | Share of pixels that graying the object changes, and whether the image is close to square |

## `enh_x_*_baseblur8` (unit N, restoration control)

The baseline is the whole image under blur radius 8. `s_clean` and `g_clean` are the score and the gap on
that blurred baseline. `s_restore1_<region>` and `g_restore1_<region>` are the score and the gap after the
clean pixels are put back in the `object`, the `random` control region, the `rest`, or `all` of the image.
`area` and `rand_mode` as above. `win_stored` is the clean-image outcome from unit O.
