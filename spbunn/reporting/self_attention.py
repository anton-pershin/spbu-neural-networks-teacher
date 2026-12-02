"""HTML report and Matplotlib figures for learned induction heads."""

from html import escape

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from spbunn.attention.analysis import AblationResult, HeadId, MetricValues
from spbunn.attention.pipeline import SelfAttentionResult
from spbunn.reporting.models import FigureModel, ReportModel
from spbunn.reporting.self_attention_animation import build_self_attention_animations

FIGURE_STEMS = ("self_attention_training", "self_attention_attention_maps")


def build_self_attention_report(result: SelfAttentionResult) -> ReportModel:
    """Create the complete educational report without writing artifacts."""
    settings = result.settings
    distributed_caption = (
        "Other layer-2 heads also carry induction behavior, so the mechanism is "
        "distributed rather than isolated to one head."
        if settings.model.n_heads > 1
        else (
            "This run has one layer-2 head, so the induction mechanism is "
            "not distributed."
        )
    )
    animations = build_self_attention_animations(
        result.example,
        ordinary_vocab_size=settings.data.ordinary_vocab_size,
        interval_ms=settings.report.animation_interval_ms,
    )
    html_content = _report_html(result, animations)
    figures = (
        FigureModel(
            figure=_training_figure(result),
            artifact_name=FIGURE_STEMS[0],
            caption=(
                "Figure 1 — Training and circuit formation. Top left: first-copy "
                "and repeat cross-entropy. Top right: next-token accuracy. Bottom: "
                "previous-token attention for every layer-1 head and induction "
                "attention for every layer-2 head at configured checkpoints. "
                "Scores are descriptive measurements, not acceptance thresholds."
            ),
        ),
        FigureModel(
            figure=_attention_map_figure(result),
            artifact_name=FIGURE_STEMS[1],
            caption=(
                "Figure 2 — Learned attention maps for the concrete repeated "
                "sequence. Rows are query positions and columns are key positions. "
                "Dashed lines mark the repeat boundary. The strongest previous-token "
                f"head is {result.previous_head.display_name}; the strongest "
                f"induction head is {result.induction_head.display_name}. "
                f"{distributed_caption}"
            ),
        ),
    )
    return ReportModel(
        title=settings.report.title,
        artifact_name=settings.report.artifact_name,
        html_content=html_content,
        figures=figures,
    )


def _training_figure(result: SelfAttentionResult) -> Figure:
    history = result.history
    steps = np.asarray([item.step for item in history])
    with plt.rc_context(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "lines.linewidth": 2,
            "svg.fonttype": "none",
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for metric, axis, ylabel in (
            ("loss", axes[0, 0], "Cross-entropy (nats)"),
            ("accuracy", axes[0, 1], "Accuracy (%)"),
        ):
            for region, label in (("first", "First copy"), ("repeat", "Repeat")):
                attribute = (
                    f"{region}_{metric}" if metric == "accuracy" else f"{region}_loss"
                )
                values = np.asarray(
                    [getattr(item.evaluation.metrics, attribute) for item in history]
                )
                if metric == "accuracy":
                    values = 100 * values
                x_values, y_values = _prune(
                    steps, values, result.settings.report.figure_max_points
                )
                axis.plot(x_values, y_values, marker="o", markersize=5, label=label)
            axis.set_xlabel("Training update")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.25)
            axis.legend()
        for layer, axis, title in (
            (0, axes[1, 0], "Previous-token attention"),
            (1, axes[1, 1], "Induction attention"),
        ):
            for head in range(result.settings.model.n_heads):
                head_id = HeadId(layer, head)
                values = np.asarray(
                    [
                        (
                            item.evaluation.attention.previous[head_id]
                            if layer == 0
                            else item.evaluation.attention.induction[head_id]
                        )
                        for item in history
                    ]
                )
                x_values, y_values = _prune(
                    steps, values, result.settings.report.figure_max_points
                )
                axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    markersize=4,
                    label=head_id.display_name,
                )
            axis.set_xlabel("Training update")
            axis.set_ylabel("Mean attention weight")
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.25)
            axis.legend(title=title)
        fig.tight_layout()
    return fig


def _attention_map_figure(result: SelfAttentionResult) -> Figure:
    example = result.example
    ordinary_vocab_size = result.settings.data.ordinary_vocab_size
    labels = [
        f"{position}:{_token_label(token, ordinary_vocab_size)}"
        for position, token in enumerate(example.tokens)
    ]
    with plt.rc_context(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.titlesize": 14,
            "svg.fonttype": "none",
        }
    ):
        fig, axes = plt.subplots(2, example.attentions[1].shape[0], figsize=(18, 9))
        axes = np.asarray(axes).reshape(2, example.attentions[1].shape[0])
        image = None
        for layer in range(2):
            for head in range(result.settings.model.n_heads):
                axis = axes[layer, head]
                image = axis.imshow(
                    example.attentions[layer][head].numpy(),
                    vmin=0,
                    vmax=1,
                    cmap="viridis",
                )
                title = HeadId(layer, head).display_name
                if HeadId(layer, head) == result.previous_head:
                    title += " — previous-token"
                if HeadId(layer, head) == result.induction_head:
                    title += " — top induction"
                axis.set_title(title)
                axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=12)
                axis.set_yticks(range(len(labels)), labels, fontsize=12)
                axis.set_xlabel("Key position:token")
                axis.set_ylabel("Query position:token")
                boundary = example.prefix_length + 0.5
                axis.axhline(boundary, color="white", linestyle="--", linewidth=1)
                axis.axvline(boundary, color="white", linestyle="--", linewidth=1)
        fig.tight_layout()
        if image is not None:
            colorbar = fig.colorbar(image, ax=axes, shrink=0.65)
            colorbar.set_label("Attention weight", fontsize=14)
            colorbar.ax.tick_params(labelsize=12)
    return fig


def _report_html(result: SelfAttentionResult, animations: str) -> str:
    settings = result.settings
    final = result.final.metrics
    generalization = result.generalization.metrics
    generalization_title = f"{settings.generalization.repeats}-copy generalization"
    distributed_text = (
        "The table includes every head because induction reading is distributed."
        if settings.model.n_heads > 1
        else "The table includes the only layer-2 head; induction is not distributed."
    )
    return rf"""
<section>
<h1>{escape(settings.report.title)}</h1>
<p>This report trains a small transformer and inspects what it learns. The main
result is a working induction mechanism: when the model sees
\([A][B]\cdots[A]\), layer-2 heads promote \([B]\) as the next token. The
attention weights are learned from synthetic sequences. They are not set by hand.</p>
<p><strong>Reading guide.</strong> Start with the repeated-sequence task and the
scaled dot-product equations. Then inspect training, the learned attention maps,
and the two animations. Finally, use the copying and ablation tables to check
how the heads affect predictions.</p>
<p>Sources: <a href="https://getsomemath.ru/subtopic/deep_learning/transformers/self_attention">GetSomeMath self-attention</a>;
<a href="https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html">Olsson et al., In-context Learning and Induction Heads</a>;
<a href="https://transformer-circuits.pub/2021/framework/index.html">Elhage et al., A Mathematical Framework for Transformer Circuits</a>.</p>
</section>
<section>
<h2>1. Task: predict the repeated token, not a memorized bigram</h2>
<p>Each sequence contains BOS, a random prefix, and an exact copy of that prefix.
The prefix length varies uniformly from {settings.data.minimum_prefix_length} to
{settings.data.maximum_prefix_length}. A random boundary prevents a fixed positional
shortcut. The first copy is mostly unpredictable. In the second copy, the model
can use earlier context.</p>
<p>For example, if the prefix is \([A][B][C]\), the input is
\([\mathrm{{BOS}}][A][B][C][A][B][C]\). At the second \([A]\), induction should
promote \([B]\). The rule applies to arbitrary token IDs, so memorizing one fixed
bigram does not solve the task.</p>
</section>
<section>
<h2>2. Two-layer scaled dot-product self-attention</h2>
<p>For every token embedding \(\bm{{x}}_i\), each head computes
\(\bm{{k}}_i=\bm{{b}}_k+\bm{{W}}_k\bm{{x}}_i\),
\(\bm{{q}}_i=\bm{{b}}_q+\bm{{W}}_q\bm{{x}}_i\), and
\(\bm{{v}}_i=\bm{{b}}_v+\bm{{W}}_v\bm{{x}}_i\). This implementation uses zero
projection biases. For query position \(i\), the causal mask permits keys
\(j\leq i\):</p>
\[
a_{{ij}}=\frac{{\exp(\bm{{q}}_i^T\bm{{k}}_j/\sqrt{{D_k}})}}
{{\sum_{{\ell\leq i}}\exp(\bm{{q}}_i^T\bm{{k}}_\ell/\sqrt{{D_k}})}},
\qquad \mathrm{{Att}}_i=\sum_{{j\leq i}}a_{{ij}}\bm{{v}}_j.
\]
<p>Each layer adds its attention update to the residual stream. The model has
exactly two attention layers, four heads per layer, residual dimension 32 in the
production configuration, and a linear unembedding. It has no MLP or layer
normalization. Learned absolute position embeddings replace the Press-like
positional mechanism in Olsson et al.</p>
<p>A raw-token one-layer head cannot make its key at the attended token depend on
that token's predecessor. The first layer supplies this missing information.
The second layer can then match the current token with an earlier prefix.</p>
</section>
<section>
<h2>3. Training and measured circuit formation</h2>
<p>The production run uses {settings.training.steps} updates, batch size
{settings.training.batch_size}, AdamW with learning rate
{settings.training.learning_rate}, and weight decay
{settings.training.weight_decay}. The model seed is {settings.training.model_seed}.
The run has {result.parameter_count:,} trainable parameters and updates them with
norm {result.parameter_update_norm:.6f}. This run took
{result.elapsed_seconds:.2f} seconds on its execution environment; runtime is not
a portable guarantee.</p>
{_metrics_table("Final two-copy evaluation", final)}
<p>Figure 1 separates first-copy and repeat targets. It also shows how the
previous-token and induction scores change at the configured checkpoints.</p>
</section>
<section>
<h2>4. Score definitions and selected heads</h2>
<p>The <strong>previous-token score</strong> is mean attention from query \(t\)
to key \(t-1\). On two-copy sequences, the <strong>induction score</strong> is
mean attention from a second-copy query to the token after the corresponding
position in the first copy. The last prefix token is excluded because its next
target lies outside the repeated region. Head selection uses only these
predeclared scores.</p>
<p>The selected previous-token head is
<strong>{result.previous_head.display_name}</strong>.
The selected induction head is
<strong>{result.induction_head.display_name}</strong>.
{distributed_text}</p>
{_head_scores_table(result)}
</section>
<section>
<h2>5. Learned attention maps</h2>
<p>Figure 2 uses the first shortest-prefix evaluation sequence. This selection
rule does not use prediction quality. Inspect the off-diagonal previous-token
pattern in layer 1 and the layer-2 links from the second copy to values after
corresponding positions in the first copy.</p>
</section>
{animations}
<section>
<h2>8. Generalization from two copies to {settings.generalization.repeats}</h2>
<p>Training used two copies. The following fixed evaluation uses prefixes of
{settings.generalization.prefix_length} random tokens repeated
{settings.generalization.repeats} times without retraining. Generalization
induction scores sum attention over all earlier canonical copies.</p>
{_metrics_table(generalization_title, generalization)}
{_generalization_head_scores_table(result)}
</section>
<section>
<h2>9. Output-value copying</h2>
<p>For each head, the direct token path is
\(C_h=E V_h^T O_h^T U^T\) under the row-vector convention. A positive diagonal
means that the path increases the logit of the same token it reads. This is the
copying property required by the empirical induction-head definition. The
measurement includes the complete probe vocabulary, including BOS and PAD.</p>
</section>
<section>
<h2>10. Full head-output ablations</h2>
<p>Ablation zeros a head's output before its output projection. Layer-1 ablation
can change later attention and values. These are full head-output ablations,
not Olsson et al.'s pattern-preserving ablations. A small effect from ablating
one layer-2 head is consistent with redundancy across the other induction heads.</p>
{_ablation_table(result.ablations)}
</section>
<section>
<h2>11. Scope and limitations</h2>
<ul>
<li>The result concerns this small synthetic task. It does not demonstrate
natural-language in-context learning, fuzzy induction, or semantic generalization.</li>
<li>The model is an Olsson-style reduced two-layer architecture, not an exact
reproduction of the original model, positional mechanism, corpus, or training scale.</li>
<li>Three investigation seeds supported this configuration, but they do not prove
that every initialization or training setup forms the same circuit.</li>
<li>Exact trained losses and attention weights can differ across CPUs and thread
counts. They are local observations, not portable model-performance thresholds.</li>
<li>The animations show real model calculations. They do not prove the complete
K-composition parameter expansion, which is outside this increment.</li>
</ul>
</section>
<section>
<h2>12. Reproducibility</h2>
<p>Data and model construction use separate deterministic seed schedules. The
fixed two-copy evaluation seed is {settings.evaluation.seed}; the fixed
{settings.generalization.repeats}-copy seed is {settings.generalization.seed}.
Each training update uses a
fresh deterministic batch. No network resource, pretrained weight, or model
checkpoint is required. The reduced test configuration uses the same components
with fewer updates and smaller tensors.</p>
</section>"""


def _metrics_table(title: str, metrics: MetricValues) -> str:
    return f"""<table><caption>{escape(title)}</caption>
<thead><tr><th>Target region</th><th>Cross-entropy (nats)</th><th>Accuracy</th></tr></thead>
<tbody>
<tr><td>All non-padded targets</td><td>{metrics.loss:.6f}</td>
<td>{100 * metrics.accuracy:.2f}%</td></tr>
<tr><td>First copy</td><td>{metrics.first_loss:.6f}</td>
<td>{100 * metrics.first_accuracy:.2f}%</td></tr>
<tr><td>Repeated copies</td><td>{metrics.repeat_loss:.6f}</td>
<td>{100 * metrics.repeat_accuracy:.2f}%</td></tr>
</tbody></table>"""


def _head_scores_table(result: SelfAttentionResult) -> str:
    rows = []
    for head in sorted(result.copying):
        copying = result.copying[head]
        rows.append(
            f"<tr><td>{head.display_name}</td>"
            f"<td>{result.final.attention.previous[head]:.6f}</td>"
            f"<td>{result.final.attention.induction[head]:.6f}</td>"
            f"<td>{copying.diagonal_mean:.6f}</td>"
            f"<td>{copying.diagonal_minus_off_diagonal:.6f}</td></tr>"
        )
    return f"""<table><thead><tr><th>Head</th><th>Previous score</th>
<th>Induction score</th><th>OV diagonal mean</th><th>Diagonal minus off-diagonal</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def _generalization_head_scores_table(result: SelfAttentionResult) -> str:
    rows = []
    for head in sorted(result.generalization.attention.previous):
        rows.append(
            f"<tr><td>{head.display_name}</td>"
            f"<td>{result.generalization.attention.previous[head]:.6f}</td>"
            f"<td>{result.generalization.attention.induction[head]:.6f}</td></tr>"
        )
    return f"""<table>
<caption>{result.settings.generalization.repeats}-copy head scores</caption>
<thead><tr><th>Head</th><th>Previous score</th><th>Induction score</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def _ablation_table(ablations: tuple[AblationResult, ...]) -> str:
    baseline = ablations[0].metrics.repeat_loss
    rows = []
    for ablation in ablations:
        heads = ", ".join(head.display_name for head in ablation.heads) or "None"
        rows.append(
            f"<tr><td>{escape(ablation.name)}</td><td>{escape(heads)}</td>"
            f"<td>{ablation.metrics.repeat_loss:.6f}</td>"
            f"<td>{ablation.metrics.repeat_loss - baseline:+.6f}</td>"
            f"<td>{100 * ablation.metrics.repeat_accuracy:.2f}%</td></tr>"
        )
    return f"""<table><thead><tr><th>Case</th><th>Removed heads</th>
<th>Repeat loss</th><th>Loss change</th><th>Repeat accuracy</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


def _prune(
    steps: np.ndarray, values: np.ndarray, maximum_points: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(steps) <= maximum_points:
        return steps, values
    indices = np.linspace(0, len(steps) - 1, maximum_points).round().astype(int)
    return steps[indices], values[indices]


def _token_label(token: int, ordinary_vocab_size: int) -> str:
    if token == ordinary_vocab_size:
        return "BOS"
    if token == ordinary_vocab_size + 1:
        return "PAD"
    return f"t{token}"
