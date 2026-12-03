# Encoder-decoder training for English-to-Russian translation

## Purpose

The M8 pipeline demonstrates how an encoder-decoder learns before attention is introduced. It trains on short English-to-Russian sentence pairs and reports:

- Training and teacher-forced validation BPE-token loss at every epoch.
- Greedy validation exact match at every epoch.
- Mean and maximum pre-clip gradient norms.
- Fixed translations at intermediate checkpoints.
- Final train, validation, and test measurements from the best validation-exact checkpoint.
- Correct and failed translations, including shortest-input diagnostics.

The model is a teaching translator, not a general-purpose system. The corpus contract is 2–5 English and 1–6 Russian word/punctuation tokens. Longer inputs are outside the investigated scope.

## Run the pipeline

From a source checkout, run:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m spbunn.scripts.encoder_decoder
```

Select an explicit output directory with:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m spbunn.scripts.encoder_decoder \
  result_dir=/tmp/spbunn-encoder-decoder \
  hydra.run.dir=/tmp/spbunn-encoder-decoder
```

The production configuration is `config/config_encoder_decoder.yaml`. Runs use the CPU and need no network access. The initial investigation estimated approximately 47 minutes on four CPU threads. The latest direct implementation run with the architecture report revision took approximately 43 minutes: 3.17 minutes of preprocessing and 39.82 minutes of recorded epoch time, plus initial and final evaluation. Runtime varies by machine, load, PyTorch version, and BLAS implementation. Exact trained values are not portable acceptance targets.

## Corpus and attribution

`spbunn/data/encoder-decoder-en-ru.tsv` contains 40,000 training, 1,000 validation, and 1,000 test pairs in deterministic order. Its SHA-256 is:

```text
ae874fbf2d9b1ab133685571f42e560dca0f69df8a951e8bf66cdca06563deff
```

The source is the 2026-02-13 ManyThings `rus-eng.zip` distribution derived from Tatoeba. The selected records use CC-BY 2.0 France. Every row retains its sentence IDs and contributor attribution. Every displayed translation in the HTML report exposes the same attribution in a disclosure element.

`spbunn/data/encoder-decoder-PROVENANCE.md` records the archive hash, selection rules, license links, and update procedure. `encoder-decoder-source-about.txt` preserves the original archive notice. ManyThings and Tatoeba warn that errors and ambiguous translations remain. The pipeline keeps one reference per normalized English source and does not claim professional review.

The packaged file was created before model training by NFC normalization, character and length filtering, normalized-source deduplication, a seeded shuffle, and sequential splitting. Pipeline runs validate the packaged hash and rows instead of downloading or recreating that selection.

## Word and BPE tokenization

English tokenization recognizes lowercase words, numbers, contractions, and punctuation. Russian tokenization recognizes lowercase Cyrillic words, numbers, hyphenated words, and punctuation. Each language uses 1,000 deterministic character-initialized BPE merges from the M5 implementation, learned only from selected training text.

Fixed English and Russian base alphabets cover every permitted character, including characters that occur only in validation or test text. This prevents whole-word unknown fallback and avoids fitting merge frequencies on held-out data. The model reserves PAD, BOS, EOS, and UNK token IDs.

The decoder reconstructs text by concatenating BPE tokens and replacing each `</w>` end-of-word marker with a space. Spaces before punctuation are removed for display. Exact match reconstructs lowercase Russian word/punctuation tokens and compares their content, order, and count with the single reference.

Raw word limits do not impose the same limits on BPE sequence lengths. Batches use the actual encoded lengths. Greedy generation has a separate 64-token limit.

## Model without attention

The production model has 1,563,043 trainable parameters:

- Separate source and target embeddings of size 128.
- A one-layer bidirectional GRU encoder with 256 hidden units per direction.
- A one-layer unidirectional GRU decoder with 256 hidden units.
- A linear bridge from 512 to 256 dimensions, followed by `tanh`.
- A linear target-vocabulary readout.
- Dropout 0.2 on embeddings and decoder readout.

The encoder uses packed sequences so padding does not define the final state. It discards all intermediate encoder outputs. Only the final forward and backward hidden states reach the bridge:

```text
h_dec[0] = tanh(W_c [h_forward[T] ; h_backward[0]] + b_c)
```

The decoder recurrence and readout are:

```text
h_dec[t] = GRU_dec(E_y y[t-1], h_dec[t-1])
p(y[t]) = softmax(W_o h_dec[t] + b_o)
```

The decoder never reads encoder outputs. There are no attention weights, context vectors, or attention modules.

## Training and evaluation

Production uses 40 epochs, Adam with learning rate 0.001, batch size 64, full teacher forcing, and gradient clipping at norm 1. Model seed 42 and data seed 1000 control model/dropout randomness and deterministic epoch-specific shuffling. Random state is isolated from the caller.

The source sequence ends with EOS. Decoder input starts with BOS and continues with reference BPE tokens. Labels contain reference BPE tokens followed by EOS. Mean cross-entropy includes non-PAD target BPE tokens and EOS.

Validation evaluates every row after every epoch. It reports teacher-forced loss and free-running greedy exact match. Greedy decoding suppresses PAD and BOS, stops each row at EOS, and enforces the 64-token limit.

The selected state has the highest validation exact match. Ties use lower validation loss and then earlier epoch. Only the current model and one best state dictionary are retained. After selection, the pipeline evaluates all validation and test rows and the first 1,000 training rows. Test data does not select the model or checkpoint.

The restored-segment investigation selected epoch 36 and measured 17.9% validation and 18.2% test exact match. The direct implementation run with the architecture report revision `f615a8c` selected epoch 37. Its best checkpoint produced:

| Evaluation set | Teacher-forced BPE loss | Greedy exact match |
|---|---:|---:|
| First 1,000 training pairs | 0.496723 | 48.90% |
| All 1,000 validation pairs | 1.575557 | 18.10% |
| All 1,000 test pairs | 1.599417 | 19.00% |

The lowest validation loss occurred at epoch 32, which illustrates why exact-match selection can choose a different state. The selected model translated four of six fixed held-out examples exactly and retained the other two failures. It also produced exact shortest-input translations including `It's warm.` → `тепло.`, `Unbelievable!` → `невероятно!`, and `See you.` → `увидимся.` These are observations, not acceptance thresholds.

## Checkpoints and report artifacts

Fixed translation samples are the first three records from each split. Production decodes them at epochs:

```text
0, 1, 2, 4, 8, 12, 16, 20, 30, 40
```

The selected checkpoint is also decoded if it differs. Three shortest records per split provide additional final diagnostics, ordered by source length, target length, then corpus position. Neither sample rule uses model output quality.

The run directory contains:

| Artifact | Content |
|---|---|
| `encoder_decoder.html` | Model and metric explanations, complete history, all checkpoint translations, final metrics, shortest-input diagnostics, attribution, and limitations |
| `encoder_decoder_architecture.svg` | Source BPE, forward/backward encoder paths, final-state bridge, teacher forcing, greedy feedback, and the explicit no-attention constraint |
| `encoder_decoder_training.svg` or `.png` | Training/validation loss and validation exact match with the selected checkpoint |
| `encoder_decoder_gradients.svg` or `.png` | Mean and maximum pre-clip gradient norms with the selected checkpoint |

The architecture diagram and numerical figures have detailed captions and no internal titles. Numerical axes use 14-point labels, 12-point tick and legend text, and linewidth at least 2. The architecture uses labeled boxes and arrows, with SVG text retained for readability. The shared writer applies the normal 102,400-byte SVG/PNG threshold; the architecture remains SVG. MathJax is embedded for offline use.

## Reduced test configuration

`config/config_test_encoder_decoder.yaml` uses the same packaged corpus but only 64 training, 16 validation, and 16 test rows. It uses 20 BPE merges, embedding and hidden size 8, two epochs, batch size 8, and one PyTorch thread. It writes `test_encoder_decoder.html` and all three figures.

```bash
python -m spbunn.scripts.encoder_decoder \
  --config-name config_test_encoder_decoder \
  result_dir=/tmp/spbunn-test-encoder-decoder \
  hydra.run.dir=/tmp/spbunn-test-encoder-decoder
```

Production training is not part of pytest or CI.

## Tests and review

Run all local checks:

```bash
MPLBACKEND=Agg python -m pytest
./run_linters.sh
python -m build
```

Focused tests cover corpus hashes and attribution, split isolation, fixed-alphabet BPE, uneven packed lengths, parameter count, no-attention model structure, masked loss, special-token suppression, EOS and length limits, deterministic training, global-state restoration, checkpoint tie-breaking, configuration validation, reduced subprocess output, offline MathJax, report escaping, figures, and orchestrator cleanup. Package inspection verifies that the corpus and notices are present in the wheel and source distribution.

A human reviewer must inspect the production report with external network access blocked and approve its mathematical and educational correctness, including the Russian examples and stated quality limits.
