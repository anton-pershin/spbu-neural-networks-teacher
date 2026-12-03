## Encoder-decoder training

**Status**: active

### Objective

Provide an executable English-to-Russian encoder-decoder training demonstration with reasonable short-sentence translations and no attention, matching the approved scope in [issue #20](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20) and the implementation contract in [the encoder-decoder general spec](../specs/20-encoder-decoder-training-general-spec.md).

### Current constraints

- Follow the constitution's Hydra pipeline, explicit-pipe, HTML-report, figure, and shared-report-writer requirements.
- Use the approved 40,000/1,000/1,000 short-sentence corpus, fixed base alphabets, and 1,000 training-only BPE merges per language.
- Use no attention. Pass only final bidirectional-GRU encoder states through a linear bridge to the decoder.
- Use dropout 0.2, full teacher forcing, greedy decoding, and best-validation-exact checkpoint selection.
- Preserve correct and failed examples. Do not impose numerical model-quality thresholds or change GetSomeMath in this increment.

### Current state

M1 supplies shared reporting. M5 supplies deterministic character-initialized BPE. M7 supplies recurrent-model and deterministic-training conventions. Earlier prototypes established that whole-word tokenization and a small corpus gave poor translations, while BPE, more short-pair data, a larger final-state-only model, and dropout gave useful no-attention quality. The M8 implementation and direct production run are complete on revision `f615a8c`, including the requested architecture SVG. Human educational review of the revised figure remains.

### Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Whole-word GRU without attention | 12,000 varied-length pairs; hidden 128; 20 epochs | Python 3.12.13; PyTorch 2.15.0+cpu; four CPU threads | No encoder-decoder example |
| C2 | BPE plus additive attention | Same pairs, then 20,000 and 40,000 short pairs; hidden 128 | Same runtime | C1 |
| C3 | Final-state-only BPE encoder-decoder | 40,000 short pairs; hidden 128 or 256; optional dropout 0.2 | Same runtime; restored model/optimizer segments for the 40-epoch dropout probe | C2 without attention |
| C4 | Repository implementation on revision `f615a8c` | Spec-defined unit, reduced-pipeline, architecture/report, static, package, and direct production checks | Project Python 3.12 environment; PyTorch 2.15.0+cpu; four CPU threads | C3 |

### Current understanding

#### Supported by evidence

- The original whole-word model had final test exact match 2.7%. Frequent `<unk>` outputs and fluent but incorrect translations made it unsuitable.
- BPE and attention improved the best 40,000-pair short-sentence candidate to 18.8% validation and 19.1% test exact match. The maintainer approved the quality but excluded attention because it occurs later in the lectures.
- Without attention, hidden 128 gave 7.9% test exact match. Hidden 256 without dropout gave 12.4%. Dropout 0.2 improved this to 15.5% at epoch 20 and 16.3% at epoch 30.
- The best no-attention probe used hidden 256 and dropout 0.2. Epoch 36 gave 17.9% validation and 18.2% test exact match. Four of six fixed held-out examples were exact. It retained failures and the short-sentence scope limit.
- Validation exact match and validation loss did not select the same late checkpoint. Exact-match selection is more direct for the required translation behavior; test data did not participate in selection.
- Fixed base alphabets are necessary. A training-derived alphabet failed on a held-out digit. Fixed alphabets avoid that failure without learning merge frequencies from held-out text.
- The direct production implementation selected epoch 37 and reached 18.10% validation and 19.00% test exact match. Four of six fixed held-out examples were exact. Preprocessing took 8.88 minutes and recorded epoch time took 51.25 minutes.

#### Tentative or unresolved

- The 40-epoch dropout probe ran in restored segments 1–20, 21–30, and 31–40, with the dropout random stream reinitialized at each segment start. The direct production run used a different dropout stream and selected epoch 37 instead of the prototype's epoch 36. Other runtimes can produce different exact values.
- Human educational review of the production report remains necessary. Offline Firefox rendering was checked by the implementer.
- Exact match against one reference is strict and does not measure every acceptable translation. Human review must assess visible outputs as well as the metric.

### Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | Does a small whole-word encoder-decoder suffice? | C1 | Final validation/test exact match was 3.2%/2.7%; training loss fell while validation loss rose after epoch 13. [Initial investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20#issuecomment-7299596441) | Reject. Unknown words and limited data produced unreasonable quality. |
| E2 | Do BPE and attention improve quality? | C2 | The 40,000-pair short-sentence model reached 18.8%/19.1% validation/test exact match and five exact translations among six fixed held-out examples. [Quality investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20#issuecomment-7303520487) | Quality became useful, but attention was excluded by the lecture order. |
| E3 | Is a larger varied-length corpus practical? | C2 | A 50,000-pair run reached 9.0% validation exact match at epoch 4, but epochs took about 3–30 minutes. It was stopped after epoch 5. Same quality-investigation evidence | Reject this compute direction. Use the explicit short-sentence contract. |
| E4 | Can a fixed-size final-state model remove attention? | C3 | Hidden 128 gave 7.9% test exact match; hidden 256 gave 12.4%. [No-attention investigation](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20#issuecomment-7320501624) | Increase state size; hidden 128 is insufficient. |
| E5 | Does dropout improve no-attention generalization? | C3 | Dropout 0.2 gave 15.5% test exact match at epoch 20 and 16.3% at epoch 30. Same no-attention evidence | Keep dropout and continue to a plateau. |
| E6 | Which no-attention checkpoint and budget are best? | C3 | Epoch 36 gave 17.9%/18.2% validation/test exact match. Best validation loss occurred at epoch 39, with 15.7%/18.1%. Exact match was measured every epoch. Same no-attention evidence | Train 40 epochs and select by highest validation exact match, with deterministic tie-breaking. Do not require epoch 36 in the direct implementation run. |
| E7 | How should held-out characters be handled? | C2 and C3 | A held-out English digit was absent from the training-derived initial BPE alphabet and caused an encoding error. | Supply fixed English and Russian base alphabets; learn merge rules only from training data. |
| E8 | Which result is compatible with the lectures? | C3 | The final no-attention candidate is within 0.9 percentage points of the attention candidate on validation and test exact match. The maintainer wrote "It is all good for me!" and applied `approved`. [Approval discussion](https://github.com/anton-pershin/spbu-neural-networks-teacher/issues/20#issuecomment-7333985746) | Implement the no-attention M8 pipeline without attention or later-course decoding methods. |
| E9 | Does the direct repository implementation preserve and improve the result? | C4 | All 403 tests passed. Formatting, import ordering, Pylint, and mypy passed for 100 source files. Wheel and source distributions contained the corpus and notices; direct wheel import loaded all 42,000 rows. Production selected epoch 37 and reached 18.10% validation and 19.00% test exact match. It generated `encoder_decoder.html` and SVG figures of 35,192 and 20,763 bytes. Offline Firefox rendered the equations and both figures. Run directory: `outputs/encoder-decoder-production`. [Production documentation](../../docs/encoder_decoder.md) records the metrics. | The implementation satisfies automated spec checks. Keep the investigation active for human educational review; do not make the observed epoch or quality values acceptance thresholds. |

| E10 | Does the requested architecture diagram preserve the production evidence? | C4 | The maintainer requested an SVG architecture diagram after approving the report content. The revision adds `encoder_decoder_architecture.svg` with source BPE, forward/backward GRUs, final-state bridge, teacher forcing, greedy feedback, and explicit discarded-output/no-attention labels. All 404 tests, static checks for 100 files, and package builds passed. The direct rerun on `f615a8c` reproduced epoch 37 and all train/validation/test metrics. It wrote three SVG figures of 17,440, 35,192, and 20,763 bytes. Offline Firefox rendered the updated report and architecture. Run directory: `outputs/encoder-decoder-production-v2`. | Keep the numerical experiment unchanged and add the presentation-only architecture revision. Request human review of the new diagram while the PR remains draft. |

### Next candidates

- [x] Implement the spec and complete reduced automated checks.
- [x] Run the direct production experiment and inspect its report.
- [ ] Obtain human educational approval with external network access blocked.
- [ ] Integrate the approved report into GetSomeMath separately if requested.

### Linked specs

- [20 — Encoder-decoder training general spec](../specs/20-encoder-decoder-training-general-spec.md): defines and bounds this implementation increment.
- [13 — BPE pipeline general spec](../specs/13-bpe-pipeline-general-spec.md): supplies the existing BPE algorithm reused by this pipeline.
