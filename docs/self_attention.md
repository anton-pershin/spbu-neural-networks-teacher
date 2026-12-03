# Self-attention and learned induction heads

## Overview

The self-attention pipeline trains a small two-layer attention-only transformer and shows how it learns to complete `[A][B] ... [A] -> [B]`. It uses a synthetic repeated-token task, not hand-set attention weights. The report explains the calculations and includes two offline animations of the learned mechanism.

The terminology follows the [GetSomeMath self-attention page](https://getsomemath.ru/subtopic/deep_learning/transformers/self_attention). The model and measurements are based on [Olsson et al., *In-context Learning and Induction Heads*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) and [Elhage et al., *A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html).

## Run the pipeline

From the repository root:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m spbunn.scripts.self_attention
```

The command needs no network resource, external dataset, pretrained model, or model checkpoint. It writes these artifacts into the Hydra-configured `result_dir`:

- `self_attention.html`
- `self_attention_accuracy.svg`
- `self_attention_previous.svg`
- `self_attention_induction.svg`
- `self_attention_attention_maps.svg` or `.png`

The shared report writer selects SVG when its serialized size is at most 102,400 bytes and PNG otherwise. The three figure-1 production plots are designed to remain SVG below that threshold. The HTML embeds MathJax, all animation code, and all required styling. It has no external script or asset dependency.

For a fast smoke run:

```bash
python -m spbunn.scripts.self_attention --config-name config_test_self_attention
```

## Repeated-sequence task

There are 32 ordinary token IDs in production. ID 32 is BOS and ID 33 is PAD. Every sequence has this form:

```text
BOS, token[0], ..., token[T - 1], token[0], ..., token[T - 1], PAD, ...
```

`T` is sampled uniformly from 8 through 16. The random prefix is independent for every sequence. PAD fills only the unused suffix. Padded targets do not contribute to loss.

The variable boundary is important. A fixed boundary could permit a positional shortcut: copy the token at a fixed offset. A variable boundary requires content-based retrieval.

Masks have three meanings:

- **First-copy mask:** targets in the first random prefix. These targets are difficult to predict from context.
- **Repeat mask:** targets in the second prefix. These targets can be predicted by copying from context.
- **Valid mask:** the union of the first-copy and repeat masks. Padded targets remain excluded.

The model is trained on every valid next-token target. First-copy and repeat metrics are reported separately.

## Model

The production model contains:

- Token embeddings and learned absolute position embeddings.
- Two causal multi-head scaled-dot-product self-attention layers with residual connections.
- Four heads per layer and residual dimension 32.
- A linear unembedding.
- No MLP, layer normalization, or dropout.

The model has **11,424 trainable parameters**. Its position table has 33 entries, which covers both the longest two-copy training sequence and the four-copy generalization sequence.

For token embedding `x[i]`, each head computes queries, keys, and values with affine maps. The projection biases are zero in this implementation. For query position `i`, causal attention permits keys `j <= i`:

```text
attention_logit[i, j] = query[i]^T key[j] / sqrt(D_k)
attention[i, j] = softmax_j(attention_logit[i, j])
attention_output[i] = sum_j attention[i, j] value[j]
```

A raw-token one-layer head cannot make the key at the attended token depend on the preceding token. The first attention layer can write that predecessor information into the residual stream. The second layer can then implement induction.

## Training configuration

The production configuration in `config/config_self_attention.yaml` uses:

| Setting | Value |
|---|---:|
| Updates | 3,000 |
| Batch size | 64 fresh sequences per update |
| Optimizer | AdamW |
| Learning rate | 0.003 |
| Weight decay | 0.01 |
| Model seed | 42 |
| Initial data seed | 1,042 |
| Evaluation sequences | 128 |
| Evaluation seed | 99,999 |
| Checkpoint interval | 250 updates |
| Four-copy evaluation sequences | 128 |
| Four-copy evaluation seed | 55,555 |

Update `s` uses data seed `1042 + s`. Data generators are local. Model construction runs in an isolated random-number context, so the pipeline restores the caller's global random state when it finishes.

The isolated seed-42 investigation run took **43.2 seconds** with Python 3.12.13, PyTorch 2.15.0+cpu, and four CPU threads. Two additional investigation seeds took about 300 seconds each when executed concurrently under CPU contention. Two implementation production runs took **87.26 seconds** and **127.52 seconds** and reproduced the seed-42 numerical results exactly. Runtime varies with machine load. These are local observations, not runtime guarantees.

## Attention scores and head selection

**Previous-token score** is mean attention from query position `t` to key position `t - 1`.

**Induction score** on two-copy sequences is mean attention from a second-copy query to the token after the corresponding position in the first copy. The last prefix token is excluded from this measurement because its next target is outside the repeated region.

The pipeline selects the strongest previous-token head only from layer 1 and the strongest induction head only from layer 2. It uses these predeclared scores, not visual preference or prediction quality. Every head remains in the tables and figures because induction reading can be distributed.

## Four-copy generalization

The generalization batch uses prefixes of eight random tokens repeated four times. Training uses only two copies, and the model is not retrained for this evaluation.

For multi-copy induction measurements, the score sums attention over all earlier canonical copies. The computed loss, accuracy, and head scores remain available in the numerical result as investigation evidence. Following maintainer review, the final HTML report omits the standalone generalization section. This is a synthetic repeated-token check, not evidence of natural-language or fuzzy induction.

## Output-value copying

For every head, the pipeline calculates this direct token circuit under the row-vector convention:

```text
C_h = E @ V_h.T @ O_h.T @ U.T
```

`E` is token embedding, `V_h` selects the head's value projection, `O_h` selects its output projection, and `U` is the unembedding. The report shows the diagonal mean and the diagonal-minus-off-diagonal mean. Positive diagonal measurements support copying: the direct path raises the logit of the token it reads.

## Full head-output ablations

Ablation zeros the selected head output before its output projection. The report includes:

1. No ablation.
2. The selected previous-token head ablated.
3. The selected induction head ablated.
4. All layer-2 heads ablated.
5. The selected previous-token head and all layer-2 heads ablated.

A layer-1 ablation can change later attention and values. These are full head-output ablations, not the pattern-preserving ablations used by Olsson et al. A small effect from one layer-2 ablation can indicate redundancy across the other induction heads.

## Animations

The report contains two independent animations. Both work offline and provide **Play**, **Pause**, **Previous**, and **Next** controls.

### Animation 1 — Follow the induction circuit

Each frame advances to the next valid query in the second copy. The token display uses:

- **Blue:** current query.
- **Orange:** earlier occurrence of the current token and source of the layer-1 previous-token edge.
- **Green:** value after that earlier occurrence; this is the induction source.
- **Yellow outline:** next-token target.

Text below the display gives the exact source positions. For induction source `B` at position `s`, the layer-1 edge is `s -> s - 1`: the head writes preceding token `A` into `B`'s residual stream. The animation does not substitute the query-local previous-token edge. A table shows every layer-2 head's attention to the green source and its direct contribution to the target logit.

Section 6 also defines this contribution mathematically. For query `t`, target `y`, and head `h`, the pre-projection head output is `o[t,h] = sum_j a[t,j,h] v[j,h]`. If `O_h` is the head's output-projection slice and `u_y` is the target's unembedding row, the direct contribution is `c[t,h](y) = u_y^T O_h o[t,h]`. Expanding `o` shows how attention weights and values determine the contribution. The ordinary target logit equals the all-layer-2-ablated logit plus `sum_h c[t,h](y)`.

### Animation 2 — Measure the induction contribution to prediction

This animation uses the same query positions. It compares:

- The ordinary model.
- The model with every layer-2 head ablated.
- The model with the selected previous-token head ablated.

Each frame shows predicted tokens, target probabilities, target logits, and every layer-2 head's direct target-logit contribution. The probability table includes the five most likely tokens under each model state and always includes the target.

The ordinary target logit minus the all-layer-2-ablated target logit equals the sum of the four direct layer-2 contributions. Tests verify this additive relation numerically.

The section ends with a measured conclusion. It reports correct-target counts and mean target probabilities for the animated frames, plus full-batch repeat loss and accuracy before and after all-layer-2 ablation. In the production model, the conclusion states that the learned induction heads make a substantial causal contribution and limits that conclusion to the investigated task. Other configurations use wording that follows the measured direction rather than assuming a positive effect.

## Figures

Figure 1 consists of three separate SVG plots:

1. `self_attention_accuracy.svg` shows first-copy and repeat accuracy. Cross-entropy remains in the numerical table and is not plotted.
2. `self_attention_previous.svg` shows previous-token attention for all layer-1 heads.
3. `self_attention_induction.svg` shows induction attention for all layer-2 heads.

`self_attention_attention_maps` is figure 2 and shows all eight attention maps for the first shortest-prefix evaluation sequence. The selection rule does not use prediction quality. Rows are queries, columns are keys, and dashed lines mark the repeat boundary.

## Investigation observations

The temporary three-seed investigation produced:

| Seed | Repeat loss | Repeat accuracy | Strong previous-token score | Layer-2 induction range | Repeat loss after previous-head ablation |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.4388 | 92.38% | 0.7341 | 0.5722–0.7661 | 3.5812 |
| 7 | 0.3924 | 93.19% | 0.7682 | 0.6333–0.7760 | 3.3044 |
| 123 | 0.4068 | 93.19% | 0.6726 | 0.6099–0.8369 | 2.5573 |

Four-copy repeat accuracy was 89.16–92.94%. Exact trained values can differ across CPUs and thread counts. These are reference observations, not acceptance thresholds.

## Scope and limitations

- The result concerns a small synthetic repeated-token task. It does not demonstrate natural-language in-context learning, fuzzy induction, or semantic generalization.
- The architecture is a reduced Olsson-style model, not an exact reproduction of the original model, positional mechanism, corpus, or training budget.
- Three investigation seeds do not prove that every initialization forms the same circuit.
- The animations use real model values, but they do not prove the complete K-composition parameter expansion.
- Echo heads were investigated but are outside the approved implementation scope.
- GetSomeMath integration is outside this repository increment.

## Tests

Run all self-attention checks:

```bash
python -m pytest -q \
  tests/test_attention_data.py \
  tests/test_attention_model.py \
  tests/test_attention_analysis.py \
  tests/test_attention_pipeline.py \
  tests/test_attention_reporting.py
```

The tests cover data structure, masks, independent attention calculations, parameter count, causal masking, residual paths, ablation parity, source indices, OV circuits, deterministic training, global RNG restoration, configuration validation, report content, figure formatting, and subprocess output.

When Node.js is available, a dependency-free DOM harness also executes both animation scripts. It checks initial rendering, timer advancement, pause, previous/next boundaries, restart, source highlighting, and head-contribution displays. Static animation checks run in every environment.

Use `config_test_self_attention.yaml` for the reduced six-update run. CI does not require induction behavior to emerge within this tiny budget. Human educational review remains necessary for the production report and both animations.
