"""Offline animations for the learned induction circuit and its predictions."""

import json
from html import escape

from spbunn.attention.analysis import (
    AblationResult,
    InductionExample,
    InductionFrame,
    ProbabilityView,
)


def build_self_attention_animations(
    example: InductionExample,
    *,
    ordinary_vocab_size: int,
    interval_ms: int,
    ablations: tuple[AblationResult, ...],
) -> str:
    """Return two independently controlled inline HTML animations."""
    if not example.frames:
        raise ValueError("The induction animations require at least one frame")
    if interval_ms < 1:
        raise ValueError("The animation interval must be positive")
    payload = _payload(example, ordinary_vocab_size, interval_ms)
    json_payload = _safe_json(payload)
    sections = "\n".join(
        (
            _circuit_section(example, ordinary_vocab_size),
            _prediction_section(example, ordinary_vocab_size, ablations),
        )
    )
    script = _ANIMATION_SCRIPT.replace("__PAYLOAD__", json_payload)
    return f"{sections}\n{script}"


def _payload(
    example: InductionExample, ordinary_vocab_size: int, interval_ms: int
) -> dict[str, object]:
    return {
        "tokens": example.tokens,
        "ordinaryVocabSize": ordinary_vocab_size,
        "repeatStart": 1 + example.prefix_length,
        "interval": interval_ms,
        "frames": [_frame_payload(frame) for frame in example.frames],
        "headNames": [f"L2 H{head + 1}" for head in range(len(example.attentions[1]))],
    }


def _frame_payload(frame: InductionFrame) -> dict[str, object]:
    return {
        "query": frame.query_position,
        "targetPosition": frame.target_position,
        "previousSource": frame.previous_source_position,
        "firstCurrent": frame.first_copy_current_position,
        "inductionSource": frame.induction_source_position,
        "currentToken": frame.current_token,
        "targetToken": frame.target_token,
        "prediction": frame.predicted_token,
        "withoutInductionPrediction": frame.without_induction_prediction,
        "withoutPreviousPrediction": frame.without_previous_prediction,
        "targetProbability": frame.target_probability,
        "withoutInductionProbability": frame.without_induction_probability,
        "withoutPreviousProbability": frame.without_previous_probability,
        "targetLogit": frame.target_logit,
        "withoutInductionTargetLogit": frame.without_induction_target_logit,
        "previousAttention": frame.previous_attention,
        "inductionAttention": frame.head_induction_attention,
        "headContributions": frame.head_target_logit_contributions,
        "probabilities": [
            {
                "token": view.token,
                "baseline": view.baseline,
                "withoutInduction": view.without_induction,
                "withoutPrevious": view.without_previous,
            }
            for view in frame.probabilities
        ],
    }


def _circuit_section(example: InductionExample, ordinary_vocab_size: int) -> str:
    first = example.frames[0]
    head_rows = _head_rows(first, include_attention=True, prefix="circuit")
    current_label = _token_label(first.current_token, ordinary_vocab_size)
    target_label = _token_label(first.target_token, ordinary_vocab_size)
    prediction_label = _token_label(first.predicted_token, ordinary_vocab_size)
    previous_description = _previous_description(first)
    induction_description = _induction_description(first)
    return f"""
<section class="induction-animation" id="circuit-animation">
<h2>6. Animation 1 — Follow the induction circuit</h2>
<p>Each frame predicts one token in the second copy. The blue cell is the
query. The orange cell is the earlier occurrence of the current token and the
source of the layer-1 previous-token edge. The green cell is the value after
that occurrence: this is where the layer-2 induction heads attend. The target
has a yellow outline.</p>
{_controls("circuit", len(example.frames))}
<div class="attention-token-stream" id="circuit-sequence">
{_token_spans("circuit", example, first, ordinary_vocab_size)}
</div>
<table class="animation-summary"><tbody>
<tr><th>Current query token</th><td id="circuit-current">{current_label}</td>
<th>Target</th><td id="circuit-target">{target_label}</td>
<th>Model prediction</th><td id="circuit-prediction">{prediction_label}</td></tr>
</tbody></table>
<p id="circuit-previous-link">{escape(previous_description)}</p>
<p id="circuit-induction-link">{escape(induction_description)}</p>
<table><thead><tr><th>Layer-2 head</th><th>Attention to green source</th>
<th>Direct contribution to target logit</th></tr></thead>
<tbody>{head_rows}</tbody></table>
{_DIRECT_CONTRIBUTION_MATH}
</section>"""


def _prediction_section(
    example: InductionExample,
    ordinary_vocab_size: int,
    ablations: tuple[AblationResult, ...],
) -> str:
    first = example.frames[0]
    prediction_label = _token_label(first.predicted_token, ordinary_vocab_size)
    no_induction_label = _token_label(
        first.without_induction_prediction, ordinary_vocab_size
    )
    no_previous_label = _token_label(
        first.without_previous_prediction, ordinary_vocab_size
    )
    probability_rows = _probability_rows(first.probabilities, ordinary_vocab_size)
    no_induction_probability = f"{first.without_induction_probability:.6f}"
    no_previous_probability = f"{first.without_previous_probability:.6f}"
    no_induction_logit = f"{first.without_induction_target_logit:.6f}"
    head_count = len(first.head_target_logit_contributions)
    return f"""
<section class="induction-animation" id="prediction-animation">
<h2>7. Animation 2 — Measure the induction contribution to prediction</h2>
<p>This animation uses the same query positions. It compares the ordinary model
with two full head-output ablations. The first ablation removes every layer-2
induction head. The second removes the selected layer-1 previous-token head.
Positive head contributions increase the target logit; negative contributions
decrease it. Values come from the trained model, not from a schematic.</p>
{_controls("prediction", len(example.frames))}
<div class="attention-token-stream" id="prediction-sequence">
{_token_spans("prediction", example, first, ordinary_vocab_size)}
</div>
<table><thead><tr><th>Model state</th><th>Prediction</th><th>Target probability</th></tr></thead>
<tbody>
<tr><td>Ordinary model</td><td id="prediction-normal-output">{prediction_label}</td>
<td id="prediction-normal-target">{first.target_probability:.6f}</td></tr>
<tr><td>All layer-2 heads ablated</td>
<td id="prediction-no-induction-output">{no_induction_label}</td>
<td id="prediction-no-induction-target">{no_induction_probability}</td></tr>
<tr><td>Previous-token head ablated</td>
<td id="prediction-no-previous-output">{no_previous_label}</td>
<td id="prediction-no-previous-target">{no_previous_probability}</td></tr>
</tbody></table>
<p>Target logit: <strong id="prediction-target-logit">{first.target_logit:.6f}</strong>.
Target logit without layer-2 heads:
<strong id="prediction-no-induction-logit">{no_induction_logit}</strong>.
The difference equals the sum of the {head_count} direct head contributions below.</p>
<table><thead><tr><th>Layer-2 head</th>
<th>Direct contribution to target logit</th></tr></thead>
<tbody>{_head_rows(first, include_attention=False, prefix="prediction")}</tbody></table>
<h4>Displayed next-token probabilities</h4>
<p>The table includes the five most likely tokens under each model state and
always includes the target.</p>
<table><thead><tr><th>Token</th><th>Ordinary</th><th>Without layer-2 heads</th>
<th>Without previous-token head</th></tr></thead>
<tbody id="prediction-probability-body">{probability_rows}</tbody></table>
{_prediction_conclusion(example, ablations)}
</section>"""


def _prediction_conclusion(
    example: InductionExample, ablations: tuple[AblationResult, ...]
) -> str:
    frames = example.frames
    count = len(frames)
    normal_mean = sum(frame.target_probability for frame in frames) / count
    no_induction_mean = (
        sum(frame.without_induction_probability for frame in frames) / count
    )
    no_previous_mean = (
        sum(frame.without_previous_probability for frame in frames) / count
    )
    normal_correct = sum(
        frame.predicted_token == frame.target_token for frame in frames
    )
    no_induction_correct = sum(
        frame.without_induction_prediction == frame.target_token for frame in frames
    )
    no_previous_correct = sum(
        frame.without_previous_prediction == frame.target_token for frame in frames
    )
    baseline = ablations[0].metrics
    without_induction = next(
        item for item in ablations if item.name == "Ablate all layer-2 heads"
    ).metrics
    positive_contribution = (
        normal_mean > no_induction_mean
        and without_induction.repeat_loss > baseline.repeat_loss
        and without_induction.repeat_accuracy < baseline.repeat_accuracy
    )
    negative_contribution = (
        normal_mean <= no_induction_mean
        and without_induction.repeat_loss <= baseline.repeat_loss
        and without_induction.repeat_accuracy >= baseline.repeat_accuracy
    )
    if positive_contribution:
        claim = (
            "The learned induction heads make a substantial causal contribution "
            "to repeated-token prediction in this model."
        )
        interpretation = (
            "The fixed evaluation batch supports this positive conclusion. Thus "
            "the attention pattern is not only a visual correlation: removing "
            "the heads destroys the useful copying behavior."
        )
    elif negative_contribution:
        claim = (
            "This run does not show a consistent positive causal contribution "
            "from induction heads."
        )
        interpretation = (
            "The fixed evaluation batch does not support a positive induction-head "
            "contribution in this run. This configuration did not learn a useful "
            "induction circuit."
        )
    else:
        claim = (
            "The animated-frame and fixed-batch measurements are mixed, so they "
            "do not support a simple causal conclusion."
        )
        interpretation = (
            "The measurements do not agree about the induction-head contribution. "
            "This configuration needs further investigation before I can conclude "
            "that a useful induction circuit formed."
        )
    return f"""
<div class="animation-conclusion">
<h3>Conclusion from section 7</h3>
<p><strong>{claim}</strong> Across the {count} animated
queries, the ordinary model predicts the target in {normal_correct}/{count} cases
and gives it mean probability {100 * normal_mean:.2f}%. After all-layer-2
ablation, there are {no_induction_correct}/{count} correct predictions and
{100 * no_induction_mean:.2f}% mean target probability. After previous-token-head
ablation, there are {no_previous_correct}/{count} correct predictions and
{100 * no_previous_mean:.2f}% mean target probability.</p>
<p>{interpretation} Ablating all layer-2 heads changes repeat loss from
{baseline.repeat_loss:.6f} to {without_induction.repeat_loss:.6f} and repeat
accuracy from {100 * baseline.repeat_accuracy:.2f}% to
{100 * without_induction.repeat_accuracy:.2f}%. This conclusion applies to the
trained synthetic model. It does not establish the same effect size in other
models or tasks.</p>
</div>"""


def _controls(name: str, frame_count: int) -> str:
    return f"""
<div class="animation-controls">
<button type="button" id="{name}-play">Play</button>
<button type="button" id="{name}-pause" disabled>Pause</button>
<button type="button" id="{name}-prev" disabled>Previous</button>
<button type="button" id="{name}-next">Next</button>
</div>
<p class="animation-status" id="{name}-status" aria-live="polite">
Step 1 of {frame_count}</p>"""


def _token_spans(
    name: str,
    example: InductionExample,
    frame: InductionFrame,
    ordinary_vocab_size: int,
) -> str:
    spans = []
    for position, token in enumerate(example.tokens):
        classes = ["attention-token"]
        classes.extend(_position_classes(frame, position))
        if position == 1 + example.prefix_length:
            classes.append("repeat-start")
        label = _token_label(token, ordinary_vocab_size)
        spans.append(
            f'<span id="{name}-token-{position}" class="{" ".join(classes)}" '
            f'title="Position {position}">{label}</span>'
        )
    return "\n".join(spans)


def _position_classes(frame: InductionFrame, position: int) -> list[str]:
    classes = []
    if position == frame.query_position:
        classes.append("current-query")
    if position == frame.previous_source_position:
        classes.append("previous-source")
    if position == frame.induction_source_position:
        classes.append("induction-source")
    if position == frame.target_position:
        classes.append("target-token")
    return classes


def _head_rows(frame: InductionFrame, *, include_attention: bool, prefix: str) -> str:
    rows = []
    for head, contribution in enumerate(frame.head_target_logit_contributions):
        attention = (
            f'<td id="{prefix}-head-{head}-attention">'
            f"{frame.head_induction_attention[head]:.6f}</td>"
            if include_attention
            else ""
        )
        rows.append(
            f"<tr><td>L2 H{head + 1}</td>{attention}"
            f'<td id="{prefix}-head-{head}-contribution">'
            f"{contribution:.6f}</td></tr>"
        )
    return "".join(rows)


def _probability_rows(
    views: tuple[ProbabilityView, ...], ordinary_vocab_size: int
) -> str:
    return "".join(
        f"<tr><td>{_token_label(view.token, ordinary_vocab_size)}</td>"
        f"<td>{view.baseline:.6f}</td>"
        f"<td>{view.without_induction:.6f}</td>"
        f"<td>{view.without_previous:.6f}</td></tr>"
        for view in views
    )


def _previous_description(frame: InductionFrame) -> str:
    return (
        f"Layer 1: induction source position {frame.induction_source_position} "
        f"attends to previous position {frame.previous_source_position} with "
        f"weight {frame.previous_attention:.4f}. This writes the earlier "
        "occurrence of the current token into the induction source's residual "
        "stream, where layer 2 can read it as prefix information."
    )


def _induction_description(frame: InductionFrame) -> str:
    return (
        f"Layer 2: the current token at position {frame.query_position} also "
        f"occurred at position {frame.first_copy_current_position}. The token "
        f"after that earlier occurrence is at position "
        f"{frame.induction_source_position}. Induction heads attend there and "
        "copy its value toward the next-token logits."
    )


def _token_label(token: int, ordinary_vocab_size: int) -> str:
    if token == ordinary_vocab_size:
        return "BOS"
    if token == ordinary_vocab_size + 1:
        return "PAD"
    return f"t{token}"


def _safe_json(payload: object) -> str:
    return (
        json.dumps(payload, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


_DIRECT_CONTRIBUTION_MATH = r"""
<div class="math-explanation">
<h3>What “direct contribution to target logit” means mathematically</h3>
<p>For query position \(t\), target token \(y\), and layer-2 head \(h\), let
\(\bm{o}_{t,h}=\sum_j a_{t,j,h}\bm{v}_{j,h}\) be the pre-projection head output.
Here \(a_{t,j,h}\) is the attention weight and \(\bm{v}_{j,h}\) is the value at
key position \(j\). Let \(O_h\) be this head's slice of the output projection and
let \(\bm{u}_y^T\) be the target token's row of the unembedding matrix. The
quantity shown in the table is</p>
\[
c_{t,h}(y)
=\bm{u}_y^T O_h\bm{o}_{t,h}
=\sum_j a_{t,j,h}\bm{u}_y^T O_h\bm{v}_{j,h}.
\]
<p>Thus attention determines which values enter the head output. The output
projection and unembedding convert that output into a target-logit contribution.
The units are logits, not probabilities. Positive \(c_{t,h}(y)\) increases the
target logit; negative \(c_{t,h}(y)\) decreases it.</p>
<p>If all layer-2 heads are ablated, their complete contribution disappears.
Writing the target logit without these heads as \(z_{t,y}^{\mathrm{no\ L2}}\), the
ordinary target logit is exactly</p>
\[
z_{t,y}=z_{t,y}^{\mathrm{no\ L2}}+\sum_{h=1}^{H}c_{t,h}(y).
\]
<p>This is why the displayed logit difference equals the sum of the head
contributions. A target-probability change also depends on every other token's
logit through softmax, so the logit equation is the more direct measurement.</p>
</div>"""


_ANIMATION_SCRIPT = r"""
<style>
.induction-animation { margin: 1.5rem 0 2.5rem; }
.animation-conclusion { background: #e8f5e9; border-left: 5px solid #36873d; padding: 0.8rem 1rem; margin-top: 1rem; }
.animation-controls { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.animation-controls button { padding: 0.45rem 0.85rem; }
.animation-status { font-weight: 600; }
.attention-token-stream { display: flex; gap: 0.25rem; flex-wrap: wrap; margin: 1rem 0; }
.attention-token { border: 2px solid #c8cdd3; border-radius: 4px; padding: 0.3rem 0.45rem; background: #f5f6f8; font-family: monospace; }
.attention-token.repeat-start { margin-left: 1rem; }
.attention-token.current-query { background: #cfe5ff; border-color: #1769aa; }
.attention-token.previous-source { background: #ffe2bd; border-color: #c76800; }
.attention-token.induction-source { background: #d7f2dc; border-color: #2e7d3b; }
.attention-token.target-token { border-color: #b58b16; box-shadow: 0 0 0 2px #ffdf66; }
.induction-animation td, .induction-animation th { padding: 0.35rem 0.55rem; }
</style>
<script>
(() => {
  const config = __PAYLOAD__;
  const states = {
    circuit: { index: 0, timer: null },
    prediction: { index: 0, timer: null }
  };
  const byId = (id) => document.getElementById(id);
  const tokenLabel = (token) => {
    if (token === config.ordinaryVocabSize) return "BOS";
    if (token === config.ordinaryVocabSize + 1) return "PAD";
    return `t${token}`;
  };
  const fixed = (value) => Number(value).toFixed(6);

  function positionClasses(frame, position) {
    const classes = ["attention-token"];
    if (position === frame.query) classes.push("current-query");
    if (position === frame.previousSource) classes.push("previous-source");
    if (position === frame.inductionSource) classes.push("induction-source");
    if (position === frame.targetPosition) classes.push("target-token");
    if (position === config.repeatStart) classes.push("repeat-start");
    return classes.join(" ");
  }

  function renderSequence(name, frame) {
    config.tokens.forEach((token, position) => {
      const element = byId(`${name}-token-${position}`);
      element.textContent = tokenLabel(token);
      element.className = positionClasses(frame, position);
      element.title = `Position ${position}`;
    });
  }

  function renderCircuit(frame) {
    byId("circuit-current").textContent = tokenLabel(frame.currentToken);
    byId("circuit-target").textContent = tokenLabel(frame.targetToken);
    byId("circuit-prediction").textContent = tokenLabel(frame.prediction);
    byId("circuit-previous-link").textContent =
      `Layer 1: induction source position ${frame.inductionSource} attends to ` +
      `previous position ${frame.previousSource} with weight ` +
      `${Number(frame.previousAttention).toFixed(4)}. This writes the earlier ` +
      "occurrence of the current token into the induction source's residual " +
      "stream, where layer 2 can read it as prefix information.";
    byId("circuit-induction-link").textContent =
      `Layer 2: the current token at position ${frame.query} also occurred at ` +
      `position ${frame.firstCurrent}. The token after that earlier occurrence is ` +
      `at position ${frame.inductionSource}. Induction heads attend there and copy ` +
      "its value toward the next-token logits.";
    config.headNames.forEach((name, head) => {
      byId(`circuit-head-${head}-attention`).textContent = fixed(frame.inductionAttention[head]);
      byId(`circuit-head-${head}-contribution`).textContent = fixed(frame.headContributions[head]);
    });
  }

  function renderPrediction(frame) {
    byId("prediction-normal-output").textContent = tokenLabel(frame.prediction);
    byId("prediction-no-induction-output").textContent = tokenLabel(frame.withoutInductionPrediction);
    byId("prediction-no-previous-output").textContent = tokenLabel(frame.withoutPreviousPrediction);
    byId("prediction-normal-target").textContent = fixed(frame.targetProbability);
    byId("prediction-no-induction-target").textContent = fixed(frame.withoutInductionProbability);
    byId("prediction-no-previous-target").textContent = fixed(frame.withoutPreviousProbability);
    byId("prediction-target-logit").textContent = fixed(frame.targetLogit);
    byId("prediction-no-induction-logit").textContent = fixed(frame.withoutInductionTargetLogit);
    config.headNames.forEach((name, head) => {
      byId(`prediction-head-${head}-contribution`).textContent = fixed(frame.headContributions[head]);
    });
    const body = byId("prediction-probability-body");
    body.replaceChildren();
    frame.probabilities.forEach((view) => {
      const row = document.createElement("tr");
      [tokenLabel(view.token), fixed(view.baseline), fixed(view.withoutInduction), fixed(view.withoutPrevious)]
        .forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.appendChild(cell);
        });
      body.appendChild(row);
    });
  }

  function render(name) {
    const state = states[name];
    const frame = config.frames[state.index];
    byId(`${name}-status`).textContent = `Step ${state.index + 1} of ${config.frames.length}`;
    byId(`${name}-play`).disabled = state.timer !== null;
    byId(`${name}-pause`).disabled = state.timer === null;
    byId(`${name}-prev`).disabled = state.index === 0;
    byId(`${name}-next`).disabled = state.index === config.frames.length - 1;
    renderSequence(name, frame);
    if (name === "circuit") renderCircuit(frame);
    else renderPrediction(frame);
  }

  function pause(name) {
    const state = states[name];
    if (state.timer !== null) {
      clearInterval(state.timer);
      state.timer = null;
    }
    render(name);
  }

  function play(name) {
    const state = states[name];
    if (state.timer !== null) return;
    if (state.index === config.frames.length - 1) state.index = 0;
    state.timer = setInterval(() => {
      if (state.index === config.frames.length - 1) pause(name);
      else {
        state.index += 1;
        render(name);
      }
    }, config.interval);
    render(name);
  }

  function step(name, delta) {
    const state = states[name];
    pause(name);
    state.index = Math.max(0, Math.min(config.frames.length - 1, state.index + delta));
    render(name);
  }

  Object.keys(states).forEach((name) => {
    byId(`${name}-play`).addEventListener("click", () => play(name));
    byId(`${name}-pause`).addEventListener("click", () => pause(name));
    byId(`${name}-prev`).addEventListener("click", () => step(name, -1));
    byId(`${name}-next`).addEventListener("click", () => step(name, 1));
    render(name);
  });
})();
</script>"""
