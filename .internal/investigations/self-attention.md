## Self-attention demonstration

**Status**: active

### Objective

Provide an executable teaching example that shows how trained self-attention completes `[A][B] ... [A] -> [B]` through a previous-token head and induction heads. Link the approved requirements in [issue #21](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/21) and the implementation contract in [the self-attention general spec](../specs/21-self-attention-general-spec.md). Make the induction-head contribution to overall prediction visible in offline animations.

### Current constraints

- Follow the constitution's Hydra pipeline, explicit-pipe, HTML-report, figure, and shared-report-writer requirements.
- Use a trained two-layer attention-only model rather than hand-set weights or a one-layer approximation.
- Keep the reduced synthetic task and CPU budget. Do not reproduce the original Olsson et al. natural-language training scale.
- Use previous-token and induction heads as the demonstrated behaviors. Echo heads are outside the approved implementation scope.
- Include circuit-path and prediction-contribution animations with Play, Pause, Previous, and Next controls.
- Keep GetSomeMath integration outside this repository change.

### Current state

The repository has no transformer or self-attention pipeline. M1 supplies the shared report model and writer. Existing pipelines provide thin Hydra orchestrators, typed filters, report builders, offline MathJax, and controlled HTML animation patterns. Temporary probes show that an 11,424-parameter two-layer model learns the intended behavior in less than one minute for the isolated main run on the investigated CPU setup.

### Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Temporary hand-constructed one-layer probe | Explicit previous-token features; repeated four-token patterns | Python 3.12 standard library | No self-attention example |
| C2 | Temporary two-layer attention-only training probe | Random-boundary repeated sequences; two-copy training and four-copy generalization; three seeds | Python 3.12.13; PyTorch 2.15.0+cpu; four CPU threads | C1 |
| C3 | Repository implementation on this branch | Spec-defined unit, scientific, report, animation, subprocess, static, and package checks | Project Python 3.12 virtual environment; CPU | C2 |

### Current understanding

#### Supported by evidence

- A standard one-layer model cannot construct the full induction circuit from raw token embeddings. Supplying previous-token features makes a behavioral approximation possible but does not satisfy the maintainer's trained-model requirement.
- The original Olsson et al. small models used context length 8,192, vocabulary size 65,536, residual dimension 768, 12 heads per layer, and about 10 billion training tokens. Their small-model phase change occurred at about 1–3 billion tokens. This scale is unsuitable for the intended pipeline.
- A reduced two-layer model with four heads per layer and residual dimension 32 has 11,424 parameters and learned the intended behavior on random-boundary synthetic sequences.
- Across seeds 42, 7, and 123, repeat accuracy was 92.38–93.19%, the selected layer-1 previous-token score was 0.6726–0.7682, and all layer-2 heads acquired induction behavior. Their OV copying measurements were positive.
- Previous-token-head ablation increased repeat loss from 0.3924–0.4388 to 2.5573–3.5812. Single-induction-head ablation had a smaller effect because induction reading is distributed across layer-2 heads.
- Two-copy training generalized to four-copy evaluation with 89.16–92.94% repeat accuracy.
- No distinct echo head emerged in the investigated configuration. The maintainer removed echo heads from scope instead of adding a different task or objective.

#### Tentative or unresolved

- Human educational review of the final production report and both animations remains necessary.
- The reduced model uses learned absolute position embeddings rather than the Press-like positional mechanism in Olsson et al. It preserves the circuit type, not the exact original implementation or training distribution.
- Three probe seeds support this configuration only. They do not establish universal circuit formation or natural-language in-context learning.
- Exact trained values may differ across CPUs and thread counts. The specification must not impose portable performance thresholds.

### Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | Can a one-layer hand-built head demonstrate echo and induction behavior? | C1 | Explicit previous-token features produced the intended maps and outputs on two repeated four-token patterns. [Initial investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/21#issuecomment-7304316582) | Reject after maintainer review. The approximation is not a trained model and does not show the full Olsson circuit. |
| E2 | Is the original Olsson et al. small-model configuration practical? | C2 | The paper reports 8,192-token contexts, 65,536-token vocabulary, dimension 768, 12 heads, and about 10 billion training tokens. | Reject exact reproduction. Retain two attention layers but reduce width, vocabulary, context, and training budget. |
| E3 | Does the reduced seed-42 model learn the circuit at practical cost? | C2 | The isolated run took 43.2 seconds. Repeat loss fell to 0.4388 and accuracy reached 92.38%. L1 H4 had previous score 0.7341; layer-2 induction scores were 0.5722–0.7661. Previous-head ablation raised repeat loss to 3.5812. [Trained-model investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/21#issuecomment-7318818796) | Select this architecture and training budget for the main production configuration. |
| E4 | Is the result specific to one seed? | C2 | Seeds 7 and 123 reached 93.19% repeat accuracy and also learned previous-token and distributed induction heads. They ran concurrently and took about 300 seconds each under contention. | Retain as robustness evidence. Do not use concurrent times as the single-run production estimate. |
| E5 | Does two-copy training generalize to four copies? | C2 | All seeds retained 89.16–92.94% repeat accuracy and strong induction scores. The first temporary generalization calculation exposed a batch-mask broadcasting error; the corrected mask produced bounded, consistent metrics. | Include four-copy evaluation and regression tests for batch-mask semantics. Keep the corrected evaluation source with the investigation evidence. |
| E6 | Did an echo head emerge? | C2 | Best echo scores stayed at most 0.1002 for two copies and 0.0961 for four copies. [Maintainer decision](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/21#issuecomment-7333944641) | Record the negative result and exclude echo-head training and analysis from the implementation. |
| E7 | How should the final report show the induction contribution? | C3 | The maintainer approved the trained result and requested animations that make the induction-head contribution to overall prediction obvious. | Add a circuit-path animation and an independent prediction-contribution animation with normal, all-induction-ablated, and previous-head-ablated views. Require offline DOM and human checks. |
| E8 | Does the repository implementation preserve the investigated behavior and expose it clearly? | C3 | The production run reproduced seed-42 repeat loss 0.438848, repeat accuracy 92.38%, and four-copy accuracy 89.16%. The selected heads are L1 H4 and L2 H1. The run took 87.26 seconds. Both figures show the expected patterns. DOM checks passed for both animations in the final MathJax-enabled report. The complete suite passed 388 tests, focused and full mypy checks passed, and the package built. [Numerical components](../../spbunn/attention), [report and animation components](../../spbunn/reporting/self_attention.py), and [animation checks](../../tests/attention_dom.py) contain the repeatable evidence. | Keep the implementation and production observations. Retain runtime as a local observation. Continue to human educational review of the published report and both animations. |
| E9 | Does independent review find presentation or coverage gaps? | C3 | Review found missing generalization head scores and a query-local previous-token edge that did not show the actual circuit. It also found a one-head figure failure, hard-coded repeat/head counts, silent Node skipping, weak DOM value checks, and no padded-loss regression. The revision renders all generalization scores, uses the `s -> s - 1` edge at induction source `s`, handles one head, derives text from settings, verifies exact rendered values, explicitly skips when Node is absent, and checks padded-target invariance. | Resolve every finding before review readiness. Require these regressions in the specification and rerun production, DOM, full-suite, static, build, and CI checks. |
| E10 | Does the review revision preserve numerical behavior and pass complete checks? | C3 | The corrected production report retains repeat loss 0.438848, repeat accuracy 92.38%, and four-copy accuracy 89.16%. It now renders all four-copy head scores and the correct `2 -> 1` initial previous-token edge. Stronger DOM checks compare every displayed value with frame data. The revised full suite passed 390 tests, all 103 files passed formatting, import-order, Pylint, and mypy checks, and the package built. The rerun took 127.52 seconds under machine load. | Keep the review revision. Republish the corrected report and wait for independent confirmation before marking the PR ready. |
| E11 | Did independent re-review confirm the corrections? | C3 | The reviewer confirmed all six findings resolved and no blocking regressions. Its only residual was wording that implied several layer-2 heads in a one-head configuration. The final wording now derives distributed-mechanism text from the configured head count while leaving production text unchanged. | Close the review findings. Run final focused checks and CI, then request human educational review. |
| E12 | Can the maintainer access the published production report? | C3 | The maintainer reported `not found` after substituting the correct public IP. The original publication had not received a successful HTTP verification. Local checks confirmed the 2,316,268-byte HTML report, both figure files, embedded MathJax, and both animation scripts. Gerry accepted a fresh publication named `self-attention-production-report-v2`; the agent cannot connect to the redacted public placeholder host. | Replace the PR link with the fresh publication and acknowledge the missing external verification. Keep the PR draft and request the maintainer to confirm access. Do not change numerical implementation for a hosting issue. |
| E13 | Does the educational review require presentation changes? | C3 | The maintainer confirmed the fresh report works and requested the direct-logit equation, an explicit section-7 conclusion, removal of section 8, and three separate figure-1 SVG plots without cross-entropy. The revision defines `c_{t,h}(y) = u_y^T O_h o_{t,h}` and its additive logit relation, computes a measured conclusion, omits generalization from the HTML, and writes accuracy/previous/induction as separate SVG artifacts. Independent review caught contradictory wording in unsuccessful-run conclusions and a one-head caption; both branches now follow the actual measurements and head count. | Keep the PR draft. Verify the revised production report, both conclusion branches, all artifact formats, the complete test suite, static checks, package build, and CI before asking for another educational review. |
| E14 | How should the report treat mixed evidence? | C3 | Final review identified a case where animated probabilities and full-batch metrics disagree. A three-way conclusion now distinguishes positive, negative, and mixed evidence without claiming that a useful circuit did or did not form. A regression covers unanimous positive, unanimous negative, and mixed cases. Production remains unanimously positive and unchanged. | Keep production v4. Run focused and full checks and CI while retaining the draft state. |
| E15 | Can the branch merge the completed M8 encoder-decoder pipeline? | C3 | Merging `origin/main` commit `2f22ed4` caused content conflicts only in the constitution and README. The resolution preserves both M8 and M9 architecture flows, component entries, roadmap dependencies, usage documentation, terminology, and test paths. The merged suite passed 449 tests, static checks passed for 115 files, and the package built. | Commit and push the merge without force-pushing. Verify GitHub reports a mergeable PR and CI passes on the merge head. |

### Next candidates

- [x] Implement and verify the specification in context C3.
- [x] Run the production pipeline and inspect numerical behavior against context C2.
- [ ] Confirm that the fresh production-report URL opens for the maintainer.
- [ ] Obtain human educational approval of the rendered report and both animations, including offline operation.
- [ ] Integrate the approved report into GetSomeMath separately if the maintainer wants it.

### Linked specs

- [21 — Self-attention general spec](../specs/21-self-attention-general-spec.md): defines and bounds this implementation increment.
