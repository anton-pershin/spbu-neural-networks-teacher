## SpbU Neural Networks constitution spec

### 1. Executive summary

#### 1.1. Project description

This project is a collection of neural network models, methods, studies, and experiments used in the Neural Networks course taught at SpbU. Each pipeline is runnable and Hydra-configured, and produces an HTML report with LaTeX support and, when needed, SVG/PNG figures in its configured run directory. These outcomes are intended for integration into `anton-pershin/getsomemath`.

#### 1.2. Project motivation

The project turns neural network concepts into executable examples that students and instructors can run, inspect, and discuss. Generating consistent reports and figures makes these examples easier to reuse in course materials and supports teaching and general understanding of neural networks.

#### 1.3. Implementation repos

- `anton-pershin/spbu-neural-networks-teacher` — the solution implementation repo; this repo is also the solution subproject's management repo.

#### 1.4. Architecture type

Pipeline architecture

#### 1.5. Execution mode

Manual

### 2. Requirement analysis

#### 2.1. Functional requirements

**FR1. Pipeline execution and report generation.** Each pipeline must be exposed as an executable script configured through Hydra. Running the script must produce an HTML report with LaTeX support in the Hydra-configured run directory.

**FR2. Figure generation.** A pipeline may generate figures needed by its report. Every generated figure must be written to the same Hydra-configured run directory as the report.

**FR3. Figure format selection.** A generated figure must be saved as SVG by default. If its SVG representation is larger than 100 KB, the pipeline must save the figure as PNG instead of SVG.

#### 2.2. Non-functional requirements

None.

#### 2.3. Preferences

**P1. Hydra-based project structure and configuration.** Follow the `hydra-repo` skill for repository layout, configuration, environment-specific settings, executable scripts, tests, documentation, and development workflow.

### 3. Acceptance criteria

No validation subproject is used. Acceptance combines automated checks with mandatory human review; no numerical model-performance thresholds are imposed.

**AC1. Pipeline outputs (FR1, FR2).** For each pipeline, run its executable script with a test Hydra configuration and verify that it completes successfully, creates an HTML report with LaTeX support in the configured run directory, and writes all generated figures to that directory.

**AC2. Figure format selection (FR3).** Automated tests must exercise figures on both sides of the 100 KB threshold and verify that a figure is saved as SVG when its SVG representation is at most 100 KB and as PNG instead of SVG otherwise. For this criterion, 100 KB means 102,400 bytes.

**AC3. Human review (FR1–FR3).** A human reviewer must open each pipeline's report, inspect its rendered content and figures for educational correctness and compliance with the output contract, and explicitly approve the pipeline. Passing automated checks alone is not sufficient for acceptance.

### 4. Overall solution design

#### 4.1. High-level design

Each executable script implements one pipeline with its own orchestrator. Solid arrows denote unidirectional, in-memory data pipes; dotted arrows denote filter invocation by an orchestrator. Numerical filters are independent of file output, and every pipeline terminates in the shared report writer.

**Simple convolution — `simple_convolution.py` orchestrator**

```mermaid
flowchart LR
  O["Simple convolution orchestrator"] -. invokes .-> P["Image and kernel producer"]
  P -- "Images and convolution kernels" --> T["Convolution evaluator"]
  T -- "Original and convolved images" --> B["Convolution report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Hidden norms propagation — `hidden_norms_propagation.py` orchestrator**

```mermaid
flowchart LR
  O["Hidden norms propagation orchestrator"] -. invokes .-> P["Random MLP input producer"]
  P -- "Inputs, output gradients, and experiment settings" --> T["Propagation diagnostics evaluator"]
  T -- "Norm and conditioning results" --> B["Propagation diagnostics report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Learning-rate schedulers — `schedulers.py` orchestrator**

```mermaid
flowchart LR
  O["Scheduler orchestrator"] -. invokes .-> P["Epoch grid producer"]
  P -- "Epoch grid and scheduler settings" --> T["Learning-rate schedule evaluator"]
  T -- "Learning-rate curves" --> B["Scheduler report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Balduzzi analysis — `balduzzi_analysis.py` orchestrator**

```mermaid
flowchart LR
  O["Balduzzi analysis orchestrator"] -. invokes .-> P["Network and input grid producer"]
  P -- "Networks and input grid" --> T["Input gradient evaluator"]
  T -- "Plain and residual input-gradient curves" --> B["Balduzzi analysis report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Loss landscape — `loss_landscape.py` orchestrator**

```mermaid
flowchart LR
  O["Loss landscape orchestrator"] -. invokes .-> P["Function data and parameter grid producer"]
  P -- "Regression data, parameter grids, and optimizer settings" --> T["Landscape and trajectory evaluator"]
  T -- "Loss landscapes, trajectories, and loss curves" --> B["Loss landscape report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Simple loss optimization — `simple_loss_optimization.py` orchestrator**

```mermaid
flowchart LR
  O["Simple loss optimization orchestrator"] -. invokes .-> P["Function data and parameter grid producer"]
  P -- "Regression data and parameter grid" --> T["Mini-batch optimization evaluator"]
  T -- "Loss landscape, parameter history, and loss history" --> B["Simple optimization report builder"]
  B -- "Report model" --> C["Report writer"]
```

**MLP width experiment — `mlp_width_experiment.py` orchestrator**

```mermaid
flowchart LR
  O["MLP width orchestrator"] -. invokes .-> P["Function regression data producer"]
  P -- "Training data and width sweep settings" --> T["Width sweep trainer"]
  T -- "Predictions and convergence metrics" --> B["MLP width report builder"]
  B -- "Report model" --> C["Report writer"]
```

**MLP depth experiment — `mlp_depth_experiment.py` orchestrator**

```mermaid
flowchart LR
  O["MLP depth orchestrator"] -. invokes .-> P["Function regression data producer"]
  P -- "Training data and depth sweep settings" --> T["Depth sweep trainer"]
  T -- "Predictions and convergence metrics" --> B["MLP depth report builder"]
  B -- "Report model" --> C["Report writer"]
```

**BPE — `bpe.py` orchestrator**

```mermaid
flowchart LR
  O["BPE orchestrator"] -. invokes .-> P["Toy and book corpus producer"]
  P -- "Word frequencies, merge settings, held-out words, and samples" --> T["BPE trainer, tokenizer, and checkpoint evaluator"]
  T -- "Toy trace, merge rules, checkpoint metrics, and tokenizations" --> B["Two-part BPE report builder"]
  B -- "Report model" --> C["Report writer"]
```

**N-gram language model — `ngram.py` orchestrator**

```mermaid
flowchart LR
  O["N-gram orchestrator"] -. invokes .-> P["Offline corpus and settings producer"]
  P -- "Corpus splits, vocabulary, and experiment settings" --> T["N-gram trainer and evaluator"]
  T -- "Metrics, probability distributions, and samples" --> B["N-gram report builder"]
  B -- "Report model" --> C["Report writer"]
```

**BPTT instability — `bptt_instability.py` orchestrator**

```mermaid
flowchart LR
  O["BPTT instability orchestrator"] -. invokes .-> P["Synthetic task and settings producer"]
  P -- "Validated audit settings" --> T["Recurrent gradient auditor"]
  T -- "Gradient curves and numerical diagnostics" --> B["BPTT report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Gradient flow audit — `gradient_flow_audit.py` orchestrator**

```mermaid
flowchart LR
  O["Gradient flow orchestrator"] -. invokes .-> P["Fixed-gap settings producer"]
  P -- "Validated audit settings" --> T["Matched copy trainer and retained-state auditor"]
  T -- "Histories, losses, gradients, and gate diagnostics" --> B["Gradient flow report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Encoder-decoder training — `encoder_decoder.py` orchestrator**

```mermaid
flowchart LR
  O["Encoder-decoder orchestrator"] -. invokes .-> P["Packaged corpus and settings producer"]
  P -- "Attributed splits, BPE tokenizers, and validated settings" --> T["No-attention trainer and checkpoint evaluator"]
  T -- "Histories, best metrics, and translations" --> B["Encoder-decoder report builder"]
  B -- "Report model" --> C["Report writer"]
```

**Self-attention — `self_attention.py` orchestrator**

```mermaid
flowchart LR
  O["Self-attention orchestrator"] -. invokes .-> P["Repeated-sequence settings producer"]
  P -- "Validated data, model, training, evaluation, and report settings" --> T["Two-layer trainer and circuit evaluator"]
  T -- "Histories, predictions, head scores, ablations, and animation frames" --> B["Self-attention report and animation builder"]
  B -- "Report model" --> C["Report writer"]
```

#### 4.2. Core components

**Orchestrators and pipeline-specific filters.** Each orchestrator is a thin Hydra entry point at the path shown below. It resolves configuration, constructs the filters, connects their pipes, and invokes them in the order shown in section 4.1. It contains no numerical experiment, figure-rendering, or report-persistence logic.

| Orchestrator | Producer filter | Transformer filter(s) | Reducer filter |
|---|---|---|---|
| `spbunn/scripts/simple_convolution.py` | Load and normalize images; construct horizontal, vertical, and diagonal kernels | Apply repeated grouped convolutions | Convolution report builder |
| `spbunn/scripts/hidden_norms_propagation.py` | Generate random MLPs, inputs, output gradients, and perturbations | Measure hidden and gradient norms, empirical sensitivity, and Jacobian spectra across initialization, depth, and residual variants | Propagation diagnostics report builder |
| `spbunn/scripts/schedulers.py` | Create the epoch grid and scheduler settings | Evaluate linear, step, reduce-on-plateau, and cosine-annealing schedules | Scheduler report builder |
| `spbunn/scripts/balduzzi_analysis.py` | Construct plain and residual deep ReLU networks and an input grid | Compute gradients of summed network outputs with respect to inputs | Balduzzi analysis report builder |
| `spbunn/scripts/loss_landscape.py` | Sample function data; construct parameter grids and optimizer configurations | Evaluate MSE landscapes and full-batch trajectories for SGD variants, RMSprop, and Adam | Loss landscape report builder |
| `spbunn/scripts/simple_loss_optimization.py` | Sample function data and construct a parameter grid | Run mini-batch SGD and compute its loss landscape | Simple optimization report builder |
| `spbunn/scripts/mlp_width_experiment.py` | Generate function-regression datasets and width-sweep settings | Search hyperparameters; train shallow ReLU models across widths and seeds; collect predictions and errors | MLP width report builder |
| `spbunn/scripts/mlp_depth_experiment.py` | Generate function-regression datasets and depth-sweep settings | Search hyperparameters; train deep plain ReLU models across depths and seeds; collect predictions and errors | MLP depth report builder |
| `spbunn/scripts/bpe.py` | Create the toy word frequencies; load and split the bundled book; construct merge, checkpoint, and sample settings | Learn ordered BPE merges; tokenize samples and held-out text; calculate checkpoint metrics | Two-part BPE report builder |
| `spbunn/scripts/ngram.py` | Load and hash-check the offline NLTK Alice corpus; preprocess sentences and construct splits, vocabulary, and experiment settings | Train count-based n-gram models; select smoothing; evaluate perplexity and sparsity; calculate conditional distributions and generate samples | N-gram report builder |
| `spbunn/scripts/bptt_instability.py` | Validate synthetic copy-task, adding-task, initialization, seed, length, and dtype-audit settings | Generate deterministic batches; unroll vanilla RNNs; measure retained hidden-state adjoints and numerical diagnostics | BPTT instability report builder |
| `spbunn/scripts/gradient_flow_audit.py` | Validate fixed-gap copy-task, model, training, evaluation, audit, seed, and dtype settings | Train matched RNN/LSTM arms; evaluate reproduction positions; measure full and direct cell-path gradients and forget-gate diagnostics | Gradient flow report builder |
| `spbunn/scripts/encoder_decoder.py` | Load and hash-check the attributed parallel corpus; select splits; fit training-only BPE; validate model, training, checkpoint, decoding, seed, and runtime settings | Train a final-state-only bidirectional-GRU encoder-decoder without attention; measure loss, exact match, and gradients; select the best validation checkpoint and decode examples | Encoder-decoder report builder |
| `spbunn/scripts/self_attention.py` | Validate repeated-sequence, model, training, evaluation, generalization, example, seed, animation, and artifact settings | Train a two-layer attention-only transformer; measure previous-token and induction behavior, copying, ablations, and animation-frame predictions | Self-attention report and animation builder |

Producers only generate or load experiment input. Transformers only compute numerical results. Each report builder is a reducer that converts its pipeline's results into a report model containing HTML content, figure objects, and artifact names. Report builders may share presentation utilities but own their pipeline-specific explanatory content. Reusable model, training, and numerical utilities are explicit dependencies of producer and transformer filters; they do not write artifacts or own pipeline orchestration.

**Pipes.** Pipes are explicit, unidirectional arguments and return values between filters; filters do not communicate through global state or the run directory.

| Pipe | Contents |
|---|---|
| Experiment input | Pipeline-specific images, kernels, numerical grids, samples, training data, parallel sentence pairs, BPE tokenizers, word frequencies, held-out words, model settings, and hyperparameter grids |
| Experiment result | Numerical curves, transformed images, predictions, translations, training histories, gradients, norms, Jacobian metrics, optimization results, token sequences, merge traces, and token-count metrics |
| Report model | HTML content, figure objects, artifact names, and optional figure captions required by the report |

**Shared report writer.** The report writer is the single consumer used by every pipeline. It writes the report model's HTML with LaTeX support and figures into the Hydra-configured run directory. For each figure, it serializes the SVG representation, saves SVG when its size is at most 102,400 bytes, and otherwise saves PNG instead of SVG. It performs no model fitting or other numerical experiment work.

**Configuration.** Hydra configurations provide pipeline parameters, random seeds, input paths, artifact names, and the run directory. Filters receive their dependencies and settings explicitly; environment-specific settings follow the `hydra-repo` layout.

### 5. Roadmap

| ID | Name | Status | Expected result |
|----|------|--------|-----------------|
| M1 | Hydra and reporting foundation | Done | The repository has the Hydra-based package, configuration, test, and documentation structure; shared report models and the report writer satisfy the run-directory and SVG/PNG output contract, with automated threshold tests. |
| M2 | Optimization pipelines | Done | `schedulers.py`, `loss_landscape.py`, and `simple_loss_optimization.py` run as Hydra-configured pipelines and produce complete HTML reports and figures through the shared components. |
| M3 | MLP architecture and propagation pipelines | Done | `mlp_width_experiment.py`, `mlp_depth_experiment.py`, `hidden_norms_propagation.py`, and `balduzzi_analysis.py` run as Hydra-configured pipelines and produce complete HTML reports and figures through the shared components. |
| M4 | Convolution pipeline | Done | `simple_convolution.py` runs as a Hydra-configured pipeline and produces a complete HTML report and figures through the shared components. |
| M5 | BPE pipeline | Done | `bpe.py` demonstrates token synthesis on a complete toy trace and evaluates a larger bundled corpus on held-out chapters, producing a complete two-part HTML report and figures through the shared components. |
| M6 | N-gram language-model pipeline | To do | `ngram.py` trains count-based unigram, bigram, and trigram models on an offline corpus and produces a complete HTML report with perplexity, sparsity, conditional-probability, and generation examples through the shared components. |
| M7 | Recurrent networks | To do | `bptt_instability.py` demonstrates exponentially vanishing and exploding BPTT gradients in vanilla RNNs on the copy memory task and adding problem. `gradient_flow_audit.py` compares trained default RNN, orthogonally initialized RNN, and LSTM arms on fixed-gap copy tasks, including per-position losses, full and direct cell-path gradients, and forget-gate diagnostics. Both pipelines produce complete HTML reports and figures through the shared components. |
| M8 | Encoder-decoder machine translation | To do | `encoder_decoder.py` trains a BPE-tokenized bidirectional-GRU encoder-decoder without attention on an offline English-to-Russian corpus. It produces a complete HTML report with an architecture SVG, training histories, gradient diagnostics, intermediate and final translations, and best-validation-checkpoint evaluation through the shared components. |
| M9 | Self-attention pipeline | To do | `self_attention.py` trains a reduced two-layer attention-only transformer on random-boundary repeated sequences and produces a complete HTML report with previous-token and induction measurements, generalization, copying, ablations, figures, and two offline animations through the shared components. |

M2, M3, M4, and M5 may proceed concurrently after M1. M6, M7, and M9 may proceed independently after M1. M8 may proceed after M5.

```mermaid
flowchart TD
  M1["M1: Hydra and reporting foundation"] --> M2["M2: Optimization pipelines"]
  M1 --> M3["M3: MLP architecture and propagation pipelines"]
  M1 --> M4["M4: Convolution pipeline"]
  M1 --> M5["M5: BPE pipeline"]
  M1 --> M6["M6: N-gram language-model pipeline"]
  M1 --> M7["M7: Recurrent networks"]
  M5 --> M8["M8: Encoder-decoder machine translation"]
  M1 --> M9["M9: Self-attention pipeline"]
```
