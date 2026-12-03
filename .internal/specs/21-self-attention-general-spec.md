## Self-attention pipeline

### 1. Executive summary

#### 1.1 Spec description

Implement one Hydra-configured pipeline that trains a reduced two-layer attention-only transformer on random-boundary repeated token sequences. The pipeline measures the learned previous-token and induction behaviors, evaluates four-copy generalization, measures output-value copying and head ablations, and writes an educational HTML report through the shared report writer. Two inline animations must show the induction circuit path and its contribution to next-token predictions.

The model choice and measured evidence are recorded in the [self-attention investigation](../investigations/self-attention.md) and [issue #21](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/21). The maintainer approved the trained two-layer model, removed echo heads from scope, and explicitly required animations that make the induction-head contribution to overall predictions clear.

#### 1.2 Spec motivation

GetSomeMath explains scaled dot-product self-attention but has no executable demonstration of the mechanism. A small trained model can show how a previous-token head in the first layer and distributed induction heads in the second layer complete `[A][B] ... [A] -> [B]` without hand-set attention weights or a large natural-language training budget.

#### 1.3 Implementation repos

- `anton-pershin/spbu-neural-networks-teacher` — solution implementation and management repo.

### 2. Requirement analysis

#### 2.1 Functional requirements

**FR1. Random-boundary repeated-sequence task.** Generate deterministic synthetic batches with 32 ordinary token IDs, a BOS token, and a PAD token. Each sequence contains BOS, a random prefix of length `T`, and an exact copy of that prefix. Sample `T` uniformly from 8 through 16 in production. Pad the unused suffix and exclude padded targets from loss. Preserve separate masks for first-copy and repeat targets. Vary the boundary to prevent a fixed positional-offset copying shortcut. Use local generators and a documented seed schedule.

**FR2. Reduced two-layer attention-only transformer.** Use token embeddings and learned absolute position embeddings, exactly two causal multi-head scaled-dot-product self-attention layers with residual connections, and a linear unembedding. Production uses four heads per layer and residual dimension 32. Do not add MLP blocks, layer normalization, dropout, or a pretrained model. Use GetSomeMath's query/key/value and attention-head terminology and equations. Compute the maximum position-embedding length from both training and generalization sequence lengths.

**FR3. Deterministic training and checkpoint measurements.** Train for 3,000 production updates with fresh batches of 64 sequences, AdamW with learning rate 0.003 and weight decay 0.01, and model seed 42. Use the investigated deterministic per-update data-seed schedule. Record loss and accuracy for first-copy and repeat targets, previous-token attention for every head, and induction attention for every head at update 0 and every 250 updates, including the final update. Use a fixed evaluation batch of 128 sequences. Preserve model construction inside an isolated random-number context and do not change the caller's global random state.

**FR4. Attention scores and head selection.** Define previous-token score as mean attention from query position `t` to key position `t - 1`. Define induction score on two-copy sequences as mean attention from a second-copy query to the token after the corresponding position in the first copy; exclude the final token of each repeated prefix because its next target is outside the repeated region. Select the strongest previous-token head only from layer 1 and the strongest induction head only from layer 2 using these predeclared scores. Do not select heads by visual preference or prediction quality.

**FR5. Four-copy generalization.** Evaluate the trained model on prefixes of eight random tokens repeated four times without retraining. Use 128 fixed sequences. For generalization attention measurements, sum induction attention over all earlier canonical copies. Compute repeat loss, repeat accuracy, previous-token scores, and induction scores as retained investigation evidence. Following maintainer review, do not include a standalone generalization section in the final report. Do not claim fuzzy, semantic, or natural-language induction from this result.

**FR6. Output-value copying and full head-output ablations.** For every head, calculate the direct token path `E @ V_h.T @ O_h.T @ U.T` under the implementation's row-vector convention. Report its diagonal mean and diagonal-minus-off-diagonal mean as copying measurements. Implement full head-output ablation before the output projection. Measure repeat metrics without ablation, with the selected previous-token head ablated, with the selected induction head ablated, with all layer-2 heads ablated, and with the selected previous-token head plus all layer-2 heads ablated. Explain that layer-1 ablation can change later attention and values and that this is not Olsson et al.'s pattern-preserving ablation.

**FR7. Concrete example and induction-circuit animation.** Select the first shortest-prefix evaluation sequence by a predeclared rule. Build one frame for every second-copy query whose next token remains inside the repeated region. Each frame must expose the current token, target token, predicted token, previous-token source position, induction source position, every layer-2 head's attention to that induction source, every layer-2 head's direct contribution to the target logit, and target probabilities under the configured ablations. For induction source `B` at position `s`, the displayed layer-1 previous-token edge must be `s -> s - 1`, with attention measured at that same edge; this writes the preceding `A` into `B`'s residual stream. Do not substitute the query-local previous-token edge. An inline **circuit-path animation** must highlight the current query, this previous-token link, the corresponding first-copy token, and the induction link while advancing through the frames. It must explain visually how `[A][B] ... [A]` produces `[B]`. Include the mathematical definition `c_{t,h}(y) = u_y^T O_h o_{t,h} = sum_j a_{t,j,h} u_y^T O_h v_{j,h}` and the exact additive relation between the ordinary target logit, the all-layer-2-ablated target logit, and the sum of head contributions. Explain why the measurement is in logits rather than probabilities.

**FR8. Prediction-contribution animation and conclusion.** Add a second independent inline animation with Play, Pause, Previous, and Next controls. For every frame, compare the ordinary model's prediction and target probability with the results after ablating all layer-2 induction heads and after ablating the selected previous-token head. Display the target logit contribution of each layer-2 head and show the ordinary and ablated top-token probabilities, including the target even when it is outside the top tokens. End the section with an explicit conclusion computed from the animated frames and full-batch ablations: state correct-target counts, mean target probabilities, and the resulting causal interpretation and scope limit. The conclusion must follow the measured direction, identify mixed evidence as inconclusive, and must not claim a positive effect when the measurements do not support one. The two animations must work offline without external scripts or assets.

**FR9. Hydra pipeline and filter boundaries.** Expose `python -m spbunn.scripts.self_attention` with production and reduced test configurations. Put data, model, training, evaluation, generalization, ablation, example, seed, animation-interval, and artifact settings in configuration. A producer returns validated typed settings. Numerical components generate data, train and evaluate the model, and construct animation frames without Hydra, Matplotlib, or artifact output. A dedicated builder creates the report model. The thin orchestrator only connects filters, invokes the shared writer, and closes figures on success and failure.

**FR10. Final educational report and figures.** Build `self_attention.html` through the existing `ReportModel` and `ReportWriter`. Use English prose with the English technical terms used by GetSomeMath. Explain the task, random-boundary rationale, scaled dot-product self-attention equations, two-layer residual structure, induction rule, score definitions, copying measurements, and ablation semantics. Include concrete predictions, plain-language reading instructions, the two animations, the section-7 conclusion, final metrics, head-score tables, and limitations. Omit the standalone generalization section. Figure 1 must be three separate SVG plots with stems `self_attention_accuracy`, `self_attention_previous`, and `self_attention_induction`: next-token accuracy, layer-1 previous-token scores, and layer-2 induction scores. Do not plot cross-entropy in figure 1. Add `self_attention_attention_maps` as figure 2 with all eight attention maps for the concrete example. Use 14-point axis labels and 12-point tick and legend text where applicable. Keep each figure-1 production SVG below the shared 102,400-byte threshold. Do not change shared writer behavior.

**FR11. Documentation, checks, and scope.** Document execution, CPU observations, data and model definitions, metrics, animation controls, configuration, artifacts, investigated observations, and tests in `docs/self_attention.md` and the README. Add the approved M9 design and roadmap entry and required attention terminology. Add focused tests and lint paths. Do not add echo-head training or analysis, a one-layer baseline, natural-language data, the original Olsson model scale, fuzzy induction, a complete K-composition proof, pretrained weights, a generic transformer framework, model serialization, another repository, or GetSomeMath integration.

#### 2.2 Non-functional requirements

**NFR1. Reproducibility and local state.** Use local `torch.Generator` instances for data and an isolated random-number context for model construction. Identical settings must produce identical numerical results on the documented runtime without changing the caller's global random state. Run on CPU. Exact trained losses and attention weights are local reference observations, not portable acceptance thresholds across CPUs or thread counts.

**NFR2. Resource safety and runtime.** Keep the production model at 11,424 parameters and retain only scalar histories and detached evaluation tensors. Execute training, evaluation, generalization, and ablations in memory without model checkpoints or network access. Use small reduced configurations in CI. Document the isolated seed-42 investigation observation of 43.2 seconds on four CPU threads as a local observation rather than a guarantee.

**NFR3. Validation and maintainability.** Reject invalid, empty, inconsistent, non-integral, non-finite, or unsupported settings with clear errors. Keep data generation, model calculations, metrics, training, animation-frame construction, configuration, and report rendering in small single-purpose components. Reuse existing reporting and animation conventions and avoid unrelated reformatting.

### 3. Acceptance criteria

**AC1. Data and model correctness (FR1, FR2, NFR3).** Tests verify exact BOS/prefix/repeat/PAD structure, variable boundaries, mask semantics, deterministic local generation, vocabulary reservation, maximum position length, parameter count, two-layer structure, causal masking, residual connections, and the absence of MLP and normalization blocks. Independent small-tensor calculations verify scaled dot-product attention and output projection.

**AC2. Training and evaluation correctness (FR3–FR5, NFR1).** Tests verify the update and checkpoint schedule, changed parameters after a tiny run, exact first/repeat masks, previous-token and induction source indices, predeclared head selection, and generalization source sums. Deterministic reduced runs restore the caller's global RNG state. No test requires the production induction behavior to emerge within the tiny CI budget or exact trained values across CPUs.

**AC3. Copying, ablation, and animation-frame correctness (FR6–FR8).** Independent small-tensor calculations verify OV circuits and full head-output ablation. Tests verify every frame's query/target/source alignment, all layer-2 attention values and direct target-logit contributions, finite probabilities in `[0, 1]`, inclusion of the target in displayed probabilities, and additive parity between the ordinary target logit and the sum of layer-2 head contributions plus the all-layer-2-ablated logit.

**AC4. Pipeline and final report outputs (FR9, FR10).** Compose production and reduced configurations and reject invalid settings. Run the reduced executable from a different working directory. Verify the HTML report, all four referenced figures, SVG/PNG exclusivity, artifact placement, embedded MathJax with bold-vector macro support, no external script, and figure cleanup after success and controlled writer failure. The three production figure-1 artifacts must be SVG below 102,400 bytes; no cross-entropy plot or standalone generalization section is allowed. Builder tests verify required equations, the direct-contribution formula, the measured section-7 conclusion, metrics, all heads, captions, 14-point axis labels, and 12-point tick and legend text.

**AC5. Offline animations (FR7, FR8).** Both animations have independent Play, Pause, Previous, and Next controls and nonempty frame data. Static and DOM checks verify initial rendering, timer advancement, pause, previous/next boundaries, restart, the exact `s -> s - 1` previous-token edge, query/source highlighting, exact target-probability comparisons, and exact head-contribution displays against frame data. Node absence must be reported as an explicit test skip rather than a silent pass. No animation loads an external script or asset. Human review must operate both animations in the final production report with network access blocked.

**AC6. Quality and scope (FR11, NFR3).** The complete test suite, focused formatting, import-order, lint, type checks, and package build pass. Documentation, README, investigation, spec, constitution, and terminology reflect the implemented scope. A diff review confirms no unrelated pipeline, echo-head analysis, another repository, or GetSomeMath change.

**AC7. Human educational review.** A human reviewer must open the final production report, inspect equations, attention maps, copying and ablation results, and explicitly approve mathematical and educational correctness. The reviewer must confirm that both animations make the previous-token → induction-head path and the induction-head contribution to overall prediction clear, that the direct-contribution equation is understandable, and that section 7 states a justified conclusion. Automated checks alone do not establish acceptance.

### 4. High-level solution design

M9 adds the following constitution flow. Yellow components are new; the report models and report writer are existing shared components.

**Self-attention — `self_attention.py` orchestrator**

```mermaid
flowchart LR
  O["Self-attention orchestrator"] -. invokes .-> P["Repeated-sequence settings producer"]
  P -- "Validated data, model, training, evaluation, and report settings" --> T["Two-layer trainer and circuit evaluator"]
  T -- "Histories, predictions, head scores, ablations, and animation frames" --> B["Self-attention report and animation builder"]
  B -- "Report model" --> C["Shared report writer<br/>EXISTING"]
  classDef current fill:#fff2cc,stroke:#d6b656,stroke-width:2px;
  class O,P,T,B current;
```

`spbunn.attention.data` owns deterministic repeated-sequence batches and masks. `spbunn.attention.model` owns the two-layer attention-only transformer and full head-output ablation. `spbunn.attention.analysis` owns metrics, OV circuits, ablations, and concrete animation frames. `spbunn.attention.pipeline` validates settings and executes training and evaluation. `spbunn.reporting.self_attention` creates explanatory HTML and four figures. `spbunn.reporting.self_attention_animation` creates the two offline inline animations. The existing report writer remains the only artifact writer.
