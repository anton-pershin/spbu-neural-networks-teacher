## Encoder-decoder training

### 1. Executive summary

#### 1.1 Spec description

Implement roadmap item M8 as one Hydra-configured English-to-Russian machine-translation pipeline. Train a BPE-tokenized, bidirectional-GRU encoder-decoder without attention on a packaged short-sentence corpus. Produce an educational HTML report with loss and exact-match histories, gradient diagnostics, translations at intermediate checkpoints, and final translations from the checkpoint selected by validation exact match.

The experiments and maintainer decisions are recorded in [issue #20](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20) and the [encoder-decoder training investigation](../investigations/encoder-decoder-training.md).

#### 1.2 Spec motivation

The GetSomeMath encoder-decoder notes need an executable demonstration before attention is introduced. A real parallel corpus, full teacher forcing, and free-running greedy decoding show both how optimization progresses and why teacher-forced loss does not guarantee correct translations. Explicit short-sentence limits and retained failures keep the quality claim honest.

#### 1.3 Implementation repos

- `anton-pershin/spbu-neural-networks-teacher` — solution implementation and management repo.

### 2. Requirement analysis

#### 2.1 Functional requirements

**FR1. Hydra entry point and reduced configuration.** Expose `python -m spbunn.scripts.encoder_decoder` with `config/config_encoder_decoder.yaml` and `config/config_test_encoder_decoder.yaml`. Put corpus limits, BPE merge counts, model dimensions, dropout, optimization, checkpoint, decoding, runtime, and artifact settings in configuration. Production uses 40 epochs; the reduced run uses at most two epochs and small data slices. Both runs write through the shared `ReportWriter` into `result_dir`.

**FR2. Packaged attributed corpus.** Package `spbunn/data/encoder-decoder-en-ru.tsv` with SHA-256 `ae874fbf2d9b1ab133685571f42e560dca0f69df8a951e8bf66cdca06563deff`, plus provenance and license notices. Load and hash-check it without network access. Require the columns `english`, `russian`, `attribution`, and `split`. Production uses the first 40,000 training rows, 1,000 validation rows, and 1,000 test rows in their packaged deterministic order. Preserve every attribution. Reject missing columns, invalid splits, duplicate normalized sources across splits, empty text or attribution, wrong counts, and rows outside the length contract.

**FR3. Text and BPE contracts.** Normalize source selection records to NFC before the vendored corpus is created. At runtime, tokenize lowercase English as words, numbers, contractions, or punctuation and lowercase Russian as Cyrillic words, numbers, hyphenated words, or punctuation. The vendored corpus contains 2–5 English and 1–6 Russian word/punctuation tokens. Learn 1,000 character-initialized BPE merges per language from the selected training text only, reusing the deterministic M5 merge rules and end-of-word marker. Supply fixed English and Russian base alphabets so every permitted character can be encoded without deriving base characters from validation or test text. Include PAD, BOS, EOS, and UNK as special model tokens. Decode by concatenating BPE tokens, replacing each end-of-word marker with a space, and removing spaces before punctuation for display only.

**FR4. Encoder-decoder without attention.** Use separate source and target embeddings of size 128, a one-layer bidirectional GRU encoder with 256 hidden units per direction, a one-layer unidirectional GRU decoder with 256 hidden units, and a linear bridge followed by `tanh` from the concatenated final encoder states to the initial decoder state. Discard all intermediate encoder outputs. The decoder must not read those outputs or calculate attention. Apply dropout `0.2` to embeddings and decoder readout. Use a linear target-vocabulary readout. Production has 1,563,043 trainable parameters. Construct and train on CPU with isolated random-number state.

**FR5. Training and validation histories.** Use Adam with learning rate `0.001`, batch size 64, full teacher forcing, and gradient clipping at norm 1. Shuffle training indices with a local generator and epoch-specific seeds. Append EOS to source and target sequences; decoder input begins with BOS. Calculate mean cross-entropy over non-PAD target BPE tokens, including EOS. Record token-weighted epoch training loss, teacher-forced validation loss, mean and maximum pre-clip gradient norms, and greedy validation exact match at every epoch, including epoch zero for validation and translations. Reject non-finite losses. Production runs 40 epochs.

**FR6. Greedy decoding and exact match.** Decode without gradients for at most 64 BPE tokens. Suppress PAD and BOS logits, choose the maximum remaining token, and stop each sequence after EOS or the length limit. Reconstruct normalized Russian word/punctuation tokens before comparison. Exact match is case-normalized, token-for-token, and length-sensitive against the single packaged reference. It is a diagnostic, not a complete translation-quality measure or an acceptance threshold.

**FR7. Checkpoint translations and selection.** Use fixed samples chosen without output-quality filtering: the first three training, three validation, and three test records, plus the three shortest records per split ordered by source length, target length, then corpus position. Decode the first samples at epochs `0, 1, 2, 4, 8, 12, 16, 20, 30, 40` and at the selected checkpoint if different. After every epoch, select the model with the highest validation exact match, breaking ties by lower validation loss and then earlier epoch. Retain only the best model state and scalar/text history. After training, load that state and evaluate all validation and test rows and the first 1,000 training rows. Do not use test data for model or checkpoint selection.

**FR8. Educational report and figures.** Build `encoder_decoder.html` through `ReportModel` and `ReportWriter`. Explain the short-sentence scope, corpus source and limitations, BPE and special tokens, the no-attention state flow, teacher forcing, greedy decoding, exact match, and checkpoint selection. Include all required checkpoint translations, final train/validation/test metrics, shortest-input diagnostics, correct and failed outputs, and plain-language interpretations. Create figures with stems `encoder_decoder_architecture`, `encoder_decoder_training`, and `encoder_decoder_gradients`. The architecture SVG must show source BPE, forward and backward GRUs, final-state-only selection, the linear/tanh bridge, decoder and Russian output, teacher-forced reference input, greedy feedback, discarded intermediate encoder outputs, and the absence of an attention path. The training figure shows training/validation loss and validation exact match; the gradient figure shows pre-clip gradient norms. Mark the selected checkpoint in the numerical figures. Use detailed captions, no internal titles, 14-point axis labels, 12-point tick and legend text, and linewidth at least 2.

**FR9. Documentation, checks, and scope.** Document execution, the investigated 47-minute estimate and actual production runtime on four CPU threads, configuration, data provenance, model equations, metrics, artifacts, investigated observations, and tests in `docs/encoder_decoder.md` and the README. Update the constitution with M8 design and roadmap entries and add required terminology. Add focused tests and lint paths. Do not add attention, beam search, scheduled sampling, a pretrained model, a generic training framework, a new runtime dependency, a numerical model-quality acceptance threshold, or GetSomeMath changes.

#### 2.2 Non-functional requirements

**NFR1. Reproducibility and local state.** Use local `random.Random` instances and `torch.random.fork_rng` so identical settings produce identical results on the documented runtime without changing the caller's global random state. Restore any temporary PyTorch thread setting. Exact trained values are not portable acceptance targets across CPUs or thread counts.

**NFR2. Resource safety.** Execute on CPU. Retain only the current model, one best state dictionary, detached scalar histories, and translation strings. Do not retain computation graphs or model snapshots for every checkpoint. The reduced configuration must run offline in CI within the normal test timeout. Package the corpus in source and wheel distributions.

**NFR3. Validation and maintainability.** Reject empty, duplicate, unsorted, non-integral, non-finite, inconsistent, or out-of-range settings with clear errors. Keep corpus loading, tokenization, model construction, training, evaluation, configuration, and report rendering in small single-purpose components. Producers only produce validated typed inputs; transformers only compute numerical/text results; report builders own presentation; the orchestrator only connects them and closes figures.

### 3. Acceptance criteria

**AC1. Corpus and BPE correctness (FR2, FR3).** Tests verify the packaged hash, 42,000 rows and split counts, required columns and attribution, normalized-source split isolation, word limits, deterministic tokenization, fixed-alphabet coverage including a held-out digit, training-only merge learning, end-of-word reconstruction, special-token identities, and source/wheel resource availability. Tiny BPE examples independently check encoding and decoding.

**AC2. Model and optimization correctness (FR4–FR6, NFR1).** Tests verify the production parameter count, bidirectional/final-state bridge, absence of encoder-output or attention modules, dropout modes, packed batch shapes, masked cross-entropy, deterministic schedules, changed parameters after a tiny update, global-RNG restoration, greedy PAD/BOS suppression, EOS termination, and length limiting. A small independent reference checks exact match and BPE reconstruction.

**AC3. Configuration and checkpoint correctness (FR1, FR5–FR7, NFR3).** Compose production and reduced configurations and verify settings and checkpoint lists. Reject invalid values. A tiny deterministic experiment verifies epoch histories, tie-broken best-exact selection, no aggregate test-metric evaluation before selection, retained samples, and identical repeated results on the documented runtime.

**AC4. Pipeline and report outputs (FR1, FR7, FR8).** Run the reduced executable from a different working directory. Verify the HTML report, all three referenced figures, SVG/PNG exclusivity, artifact placement, embedded offline MathJax with bold-vector support, no external script, and figure cleanup after success and controlled writer failure. Verify that the architecture artifact is SVG below the shared size threshold and contains every required data-flow and no-attention label. Builder tests verify equations, required explanations, every configured checkpoint and selected checkpoint, all fixed samples, final metrics, limitations, architecture patches and arrows, figure axes, selected-checkpoint markers, captions, and font sizes. A direct production run writes the complete report and preserves observed successes and failures without making them numerical acceptance thresholds.

**AC5. Project records and quality (FR9, NFR1–NFR3).** The complete test suite, focused formatting, import-order, lint, type checks, and package build pass. The spec and investigation link each other. Constitution, terminology, documentation, README, provenance, and focused static-check paths reflect M8. A diff review confirms no attention implementation, unrelated pipeline changes, runtime downloads, new dependencies, or GetSomeMath changes.

**AC6. Human educational review.** A human reviewer must open the final production report with external network access blocked, inspect the Russian examples, equations, training behavior, failures, and stated quality limits, and explicitly approve their mathematical and educational correctness. Automated checks alone do not establish acceptance.

### 4. High-level solution design

M8 adds the following constitution flow. Yellow components are new; the BPE algorithm, report models, and report writer are existing shared components.

**Encoder-decoder training — `encoder_decoder.py` orchestrator**

```mermaid
flowchart LR
  O["Encoder-decoder orchestrator"] -. invokes .-> P["Packaged corpus and settings producer"]
  P -- "Attributed splits, BPE tokenizers, and validated settings" --> T["No-attention trainer and checkpoint evaluator"]
  T -- "Histories, best metrics, and translations" --> B["Encoder-decoder report builder"]
  B -- "Report model" --> C["Shared report writer<br/>EXISTING"]
  classDef current fill:#fff2cc,stroke:#d6b656,stroke-width:2px;
  class O,P,T,B current;
```

At component level, `spbunn.encoder_decoder.data` owns corpus parsing, word tokenization, fixed-alphabet BPE wrappers, and typed encoded pairs. `spbunn.encoder_decoder.model` owns the final-state-only GRU encoder-decoder and batches. `spbunn.encoder_decoder.training` owns deterministic optimization, greedy decoding, metrics, and best-state selection. `spbunn.encoder_decoder.pipeline` validates Hydra settings and connects the numerical experiment. `spbunn.reporting.encoder_decoder` builds explanatory HTML, an architecture SVG, and two numerical figures without writing them. `spbunn.scripts.encoder_decoder` contains only Hydra setup, filter invocation, shared writing, and figure cleanup.

The vendored corpus and provenance live under `spbunn/data`. The M5 BPE implementation supplies merge learning and word tokenization; the new pipeline adds fixed base alphabets and sequence reconstruction without changing M5 behavior. No component contains an attention path.
