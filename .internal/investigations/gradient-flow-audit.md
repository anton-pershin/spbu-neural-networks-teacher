## Gradient flow audit

**Status**: active

### Objective

Provide an executable copy-memory experiment that separates vanilla-RNN gradient decay from the LSTM direct cell-state mechanism and measures what training changes. The approved scope and maintainer decisions are in [issue #17](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17) and the [gradient flow audit general spec](../specs/17-gradient-flow-audit-general-spec.md).

### Current constraints

- Follow the constitution's Hydra pipeline, explicit-pipe, HTML-report, figure, and shared-report-writer requirements.
- Reuse the merged BPTT copy task and retain the existing BPTT report behavior.
- Use separate fixed-gap runs, matched data and update budgets, zero forget bias for the main LSTM arm, and at least 128 audit sequences.
- Normalize at the last blank state before reproduction. Keep full cell gradients, vector-valued direct cell-path contributions, and scalar mean-gate products distinct.
- Treat `0.5^tau`, near-one forget gates, and a delimiter dip as references or observations, not mandatory outcomes.
- Report negative long-gap learning outcomes and avoid portable performance thresholds.
- Preserve the approved visual investigation, including all three measurement formulas and controlled animations, as a standalone artifact.

### Current state

PR #18 supplies deterministic copy batches, vanilla-RNN construction, explicit retained states, and matched-weight float64 checks. Issue #16 intentionally excluded training and LSTMs. The new pipeline needs trained-model APIs, an explicit LSTM gate recurrence, optimization and validation, a boundary-relative audit, and a dedicated report.

### Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Temporary RNN/LSTM probes | Copy task; gaps 20 and 200; batch 128; hidden size 64; fixed validation and audit batches | Python 3.12.13; PyTorch 2.15.0; CPU; one thread unless noted | Merged BPTT audit |
| C2 | Approved visual investigation | Same measured data; controlled HTML animations; standalone offline artifact | Chromium and jsdom checks | C1 |
| C3 | Repository implementation | Spec-defined unit, reduced-pipeline, report, static, and package checks | Project Python 3.12 environment; CPU | C2 |

### Current understanding

#### Supported by evidence

- An explicit recurrence must retain every separate state. A packed output alone does not expose internal recurrent adjoints.
- The full LSTM cell adjoint contains direct cell-state and other recurrent/gate paths. The direct contribution is a vector-valued forget-gate product applied to the upstream cell adjoint.
- A product of scalar mean gates can differ greatly from the direct-path vector norm because it removes gate variation and alignment with the upstream adjoint.
- With zero forget bias, the scalar mean-gate product is close to `0.5^tau`; neither measured vector norm is generally required to follow it.
- At gap 20 after 5,000 matched updates, validation loss was 1.65421 for the zero-bias LSTM, 2.08032 for the default RNN, and 2.08027 for the orthogonal arm. At 10,000 updates, the values were 0.90302, 1.80859, and 2.07961. The default-RNN gradient curve changed in the longer run.
- At gap 200 after 5,000 updates, all arms remained near memoryless loss. Matched-weight float64 ratios at lag 200 were `3.778e-85` for the default RNN and `6.264e-116` for the orthogonal arm. The zero-bias LSTM full/direct ratios were `8.555e-14` and `8.563e-14`; the bias-1 control gave `4.067e-6` and `3.680e-6`.
- Training increased the zero-bias LSTM direct-path ratio at lag 200 from `9.356e-54` to `8.563e-14`. This improved gradient flow without producing copy-task learning within the budget.
- The corrected mean forget activation at gap 200 was 0.499 before training, 0.731 after zero-bias training, and 0.902 in the bias-1 control. Near-one means and a delimiter dip are not guaranteed.
- Thread configuration can change the post-plateau training trajectory. Exact trained losses are not portable regression targets.

#### Tentative or unresolved

- Gaps 50 and 100 use the same approved fixed-gap configuration but were not separately investigated before specification.
- The production implementation must demonstrate that its packed/explicit recurrences preserve the probe's numerical behavior.
- Human educational and offline-browser review of the final production report remains necessary.

### Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | What does the merged BPTT increment supply? | C1 | PR #18 supplies copy batches, vanilla-RNN construction, retained-state audits, and float64 checks but no training or LSTM. [Issue investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17#issuecomment-7039821869) | Reuse shared task/numerical behavior in a separate pipeline; leave the BPTT report unchanged. |
| E2 | Is the full cell adjoint just a product of forget gates? | C1 | Full autograd also includes hidden-state and gate paths. The direct cell-path term can be calculated separately from one backward pass. | Plot full and direct curves with the same boundary normalization; do not call them identical. |
| E3 | Does zero forget bias imply a measured `0.5^tau` norm? | C1 | Short-lag direct values were close, but long-lag vector norms diverged. The scalar mean-gate product followed the reference. | Keep `0.5^tau` only as a mean-gate reference. Measure gates and report observed behavior. |
| E4 | Can the three arms learn gap 20 under a matched budget? | C1 | The zero-bias LSTM learned after a plateau; both RNN arms remained near baseline at update 5,000. The default RNN started learning later. [Training evidence](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17#issuecomment-7039821869) | Use 5,000 updates for the approved snapshot and show training history without a universal ranking claim. |
| E5 | Does the LSTM learn gap 200 with the same budget? | C1 | No arm learned the task. The LSTM nevertheless retained much more gradient, and its full curve matched the vector-valued direct term at measured blank-gap lags. [Gap-200 evidence](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17#issuecomment-7039821869) | Keep the negative result. Do not claim that gradient flow guarantees learning. Continue training investigation only if long-gap task success is required. |
| E6 | Did the first gate aggregation have the intended axes? | C1 | Visual preparation exposed a time/hidden-axis error. Recalculation averages over batch and hidden components per time step. Full/direct curves and loss results are unchanged. | Use corrected gate summaries and record the correction explicitly. [Visual-investigation note](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17#issuecomment-7090002730) |
| E7 | Can the investigation be explained visually with course notation? | C2 | The hosted page used GetSomeMath notation, three controlled animations, five measured figures, and five confirmation points. Fifty DOM checks passed; Chromium rendered all mathematics without external requests. The maintainer accepted all five points and requested explicit measurement formulas plus retention of the artifact. [Maintainer approval](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/17#issuecomment-7090454123) | Preserve the standalone page in [the investigation artifact](gradient-flow-audit/index.html), add the three formulas to both reports, and implement the approved spec. |
| E8 | Did implementation review find test or presentation gaps? | C3 | Review found a vacuous training-schedule assertion, missing state-parity and matched-conversion assertions, and a missing spec-to-artifact link. The revision patches training and validation aliases, compares complete recurrent states, captures converted models and batches, and adds the link. Visual layout checks also removed overlapping labels and legends. The revised full suite passed 346 tests; all static checks and the package build passed. A full-grid layout run produced five SVGs below 102,400 bytes, and Chromium rendered the report offline without errors. | Keep the stronger regressions and cleaned figure layout. Run the complete production experiment on the revised commit before review readiness. |
| E9 | Does the repository implementation reproduce the complete production experiment? | C3 | All 12 fixed-gap training cases completed on code `8847e58`. Production reproduced the investigated gap-20 losses and gradient values. At gap 200, full lag-200 values were `3.7779e-85`, `6.2643e-116`, and `8.5552e-14`; the LSTM direct value was `8.5634e-14`. The run generated `gradient_flow_audit.html` and five SVGs of 39,554 to 84,620 bytes. Offline Chromium rendered 18 mathematical containers with no errors, loaded every figure, made no external requests, and found no horizontal overflow. All figures were also visually inspected. Run directory: `/tmp/opencode/gradient_flow_production_8847e58`. Hosted report: [final gradient-flow report](http://MASKED-IP:8130/final/gradient_flow_audit.html). | The implementation and automated production evidence are complete. Retain the negative long-gap learning result and request independent educational review. AC7 remains for the human reviewer. |
| E10 | Did the final report need more educational explanation? | C3 | The maintainer preferred the investigation page and requested plain-language explanation plus smaller axis labels. The revision adds a concrete copy example, reading guides, observed interpretations, explicit conclusions, and interpretive captions. Axis labels are now 14 points; ticks and legends are 12 points. Parameter counts are derived from case results, and the no-valid-sequence convention is documented. All 346 tests, static checks, and the package build pass. A full-grid layout report kept every SVG below 102,400 bytes and passed offline Chromium checks. [Review request](https://github.com/anton-pershin/spbu-neural-networks-teacher/pull/19#issuecomment-7252025727) | Keep the numerical experiment unchanged. Regenerate the full production report on the revised commit and leave PR state changes to the maintainer. |
| E11 | Did the revised production report preserve the measurements and improve presentation? | C3 | All 12 training cases completed on `a8cd54e`. The report reproduces the gap-20 and gap-200 numerical results, now with the expanded explanations and smaller labels. It contains `gradient_flow_audit.html` (2,291,014 bytes) and five SVGs from 39,620 to 84,860 bytes. Offline Chromium rendered every equation and figure with no external requests or JavaScript errors. All figures were visually inspected. Gerry published the [revised final report](http://xxx.xxx.xxx.xxx:8123/reports/wf_7169c671d1f84f02b5b399f8653cb0f7/gradient-flow-audit-v2/gradient_flow_audit.html) and the [standalone investigation](http://xxx.xxx.xxx.xxx:8123/reports/wf_7169c671d1f84f02b5b399f8653cb0f7/gradient-flow-investigation-v2/). Run directory: `outputs/gradient-flow-audit-v2`. | The requested educational revision is complete. Keep the PR in draft state; the maintainer will change its review state manually. |

### Next candidates

- [x] Implement and check the approved pipeline and production report.
- [ ] Obtain human educational approval of the final report with external network access blocked.
- [ ] Continue long-gap training only if the maintainer requires LSTM task success at gap 200.
- [ ] Integrate approved reports into GetSomeMath separately if requested.

### Linked specs

- [17 — Gradient flow audit general spec](../specs/17-gradient-flow-audit-general-spec.md): defines this implementation increment.
- [16 — BPTT instability general spec](../specs/16-bptt-instability-general-spec.md): supplies the existing recurrent-task and numerical baseline.
