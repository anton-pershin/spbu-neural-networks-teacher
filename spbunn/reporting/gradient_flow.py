"""HTML and figures for the matched RNN/LSTM gradient-flow audit."""

import math
from collections.abc import Sequence
from html import escape
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, MaxNLocator

from spbunn.reporting.models import FigureModel, ReportModel
from spbunn.rnn.gradient_audit import LSTMGradientAudit, RNNGradientAudit
from spbunn.rnn.gradient_flow_pipeline import (
    AnyGradientAudit,
    GradientFlowCaseResult,
    GradientFlowExperimentResult,
)
from spbunn.rnn.tasks import copy_memoryless_loss

FIGURE_STEMS = (
    "gradient_flow_training",
    "gradient_flow_per_position",
    "gradient_flow_states",
    "gradient_flow_cell_path",
    "gradient_flow_forget_gates",
)
DISPLAY_ZERO_FLOOR = 1e-160
ARM_COLORS = {
    "default": "#e76f51",
    "orthogonal": "#9b5de5",
    "lstm": "#129c8c",
}
DIRECT_COLOR = "#1668b4"
SCALAR_COLOR = "#c78b24"
INITIAL_COLOR = "#7b8794"


class _SvgTextFigure(Figure):
    """Serialize labels as SVG text through a local plotting context."""

    def savefig(self, *args: Any, **kwargs: Any) -> Any:
        with plt.rc_context({"svg.fonttype": "none"}):
            return super().savefig(*args, **kwargs)


def build_gradient_flow_report(
    result: GradientFlowExperimentResult, title: str, artifact_name: str
) -> ReportModel:
    """Build the complete report without writing artifacts."""
    sections = [
        "<style>section{margin:0 0 2rem}table{border-collapse:collapse;margin:1rem 0}"
        "th,td{padding:.4rem .65rem;border-bottom:1px solid #dce4ef;text-align:right}"
        "th:first-child,td:first-child{text-align:left}figcaption{max-width:70rem}"
        ".note{padding:.8rem 1rem;border-left:4px solid #1668b4;background:#edf5fb}"
        "</style>",
        f"<h1>{escape(title)}</h1>",
        _overview(result),
        _mathematics_section(),
        _training_section(result),
        _audit_section(result),
        _verification_section(result),
        _limitations_section(),
    ]
    with plt.rc_context(
        {
            "font.size": 14.0,
            "axes.labelsize": 14.0,
            "xtick.labelsize": 12.0,
            "ytick.labelsize": 12.0,
            "legend.fontsize": 12.0,
        }
    ):
        figures = (
            _training_figure(result),
            _per_position_figure(result),
            _state_gradient_figure(result),
            _cell_path_figure(result),
            _forget_gate_figure(result),
        )
    return ReportModel(
        title=title,
        html_content="\n".join(sections),
        figures=figures,
        artifact_name=artifact_name,
    )


def _overview(result: GradientFlowExperimentResult) -> str:
    settings = result.settings
    rnn_count = next(
        case.parameter_count for case in result.cases if case.kind == "rnn"
    )
    lstm_count = next(
        case.parameter_count for case in result.cases if case.kind == "lstm"
    )
    return (
        "<section><h2>Why this experiment matters</h2>"
        "<p>A recurrent network must carry information through many steps before "
        "it can reproduce an earlier symbol. The same path also carries the "
        "training signal backward. If that signal becomes too small, the model "
        "receives little information about how to improve its memory.</p>"
        "<div class='note'><strong>Short version.</strong> The vanilla RNN "
        "gradients decay rapidly with distance. The LSTM has an additive cell "
        "path that can preserve more gradient. We measure when this helps, when "
        "it does not, and whether training actually learns the copy task.</div>"
        "<h3>The copy task in plain language</h3>"
        f"<p>Each sequence contains {settings.memorize_length} symbols, a delimiter, "
        "a fixed blank gap, and blank reproduction positions. For a small example, "
        "the model might read <code>2, 5, 7</code>, see the delimiter, wait through "
        "several blanks, and then need to produce <code>2, 5, 7</code>. Loss applies "
        "only to reproduction. Separate runs use gaps "
        f"{settings.gaps}. A model that ignores the input can do no better than "
        "uniform guessing in this reference, whose cross-entropy is "
        f"{copy_memoryless_loss(settings.symbol_count):.6f}.</p>"
        "<h3>Three matched arms</h3>"
        "<p>The arms are a default vanilla <code>tanh</code> RNN, an RNN with "
        "orthogonal recurrent initialization, and an LSTM with both forget biases "
        "set to zero. All arms receive identical training-data schedules and Adam "
        f"updates. Production uses {settings.training.updates} updates per run, "
        f"batch size {settings.batch_size}, hidden size {settings.hidden_size}, "
        f"learning rate {settings.training.learning_rate}, and seed "
        f"{settings.model_seed}.</p>"
        f"<p>At this geometry, each RNN has {rnn_count} parameters and the LSTM "
        f"has {lstm_count}. The comparison matches data and update count, not "
        "parameter count or runtime. Packed PyTorch modules make training "
        "efficient. Explicit equivalent recurrences retain each separate state "
        "for the audits.</p></section>"
    )


def _mathematics_section() -> str:
    return (
        "<section><h2>Measurements and GetSomeMath notation</h2>"
        "<p>The formulas below define the measurements. The surrounding text "
        "explains how to read them; none of the conclusions depends on formulas "
        "alone.</p>"
        r"<p>The vanilla RNN is \(\bm{h}_t=a(\bm{b}_h+\bm{W}_h\bm{h}_{t-1}+"
        r"\bm{W}_x\bm{x}_t)\), with \(a=\tanh\). The LSTM uses</p>"
        r"\[\bm{f}_t=\sigma(\bm{b}_f+\bm{W}_{xf}\bm{x}_t+\bm{W}_{hf}\bm{h}_{t-1}),\]"
        r"\[\bm{c}_t=\bm{f}_t\odot\bm{c}_{t-1}+\bm{i}_t\odot\tilde{\bm{c}}_t,"
        r"\qquad \bm{h}_t=\bm{o}_t\odot\tanh(\bm{c}_t).\]"
        "<p>In a vanilla RNN, every backward step crosses another recurrent "
        "transformation. Orthogonal initialization preserves lengths in a linear "
        "map, but nonlinear derivatives and later training can still shrink the "
        "signal. In an LSTM, a forget value near one keeps old cell information; "
        "a value near zero removes it. This provides a possible route around "
        "repeated replacement of the hidden state.</p>"
        r"<p>Let \(t_*\) be the last blank state before reproduction and let "
        r"\(L^{(b)}\) be the loss for sequence \(b\). The <strong>relative "
        r"state-gradient norm</strong> is</p>"
        r"\[\frac1B\sum_{b=1}^{B}\frac{\left\|\nabla_{\bm{h}_{t_*-\tau}^{(b)}}"
        r"L^{(b)}\right\|_2}{\left\|\nabla_{\bm{h}_{t_*}^{(b)}}L^{(b)}"
        r"\right\|_2}.\]"
        r"<p>The <strong>relative cell-gradient norm</strong> replaces "
        r"\(\bm{h}\) with \(\bm{c}\):</p>"
        r"\[\frac1B\sum_{b=1}^{B}\frac{\left\|\nabla_{\bm{c}_{t_*-\tau}^{(b)}}"
        r"L^{(b)}\right\|_2}{\left\|\nabla_{\bm{c}_{t_*}^{(b)}}L^{(b)}"
        r"\right\|_2}.\]"
        "<p>A relative norm of one means that the gradient is unchanged at that "
        "lag. A much smaller value means that little training signal remains. "
        "On a log-scaled plot, a straight downward line indicates exponential "
        "decay. A flatter line indicates better preservation across time.</p>"
        "<p>Each sequence is normalized before the batch average. The reference "
        "point avoids direct readout-loss terms at reproduction positions. One "
        "backward pass exposes every retained state.</p>"
        r"<p>One direct cell-path contribution to \(\nabla_{\bm{c}_{t-1}}L\) is "
        r"\(\bm{f}_t\odot\nabla_{\bm{c}_t}L\). After \(\tau\) direct transitions, "
        "the vector-valued term is</p>"
        r"\[\bm{f}_{t+1}\odot\cdots\odot\bm{f}_{t+\tau}\odot"
        r"\nabla_{\bm{c}_{t+\tau}}L.\]"
        "<p>The full cell gradient also includes hidden-state and other gate "
        "paths. The direct term and full gradient are therefore plotted as "
        "different quantities. The direct calculation uses the same retained "
        "gates and backward pass.</p>"
        "<p>When the full and direct curves overlap, the direct cell path is a "
        "good explanation of the measured gradient. When they separate, the "
        "other routes matter. This distinction is the mechanistic check.</p>"
        r"<p>The <strong>mean forget-gate activation</strong> at time \(t\) is</p>"
        r"\[\overline{f}_t=\frac1{BN_h}\sum_{b=1}^{B}\sum_{j=1}^{N_h}"
        r"(\bm{f}_t)_{b,j}.\]"
        "<p>This average describes the whole batch. It can hide a small group "
        "of high-retention cell components that dominate the gradient norm. "
        "That is why the mean-gate product is not a substitute for the "
        "vector-valued direct term.</p>"
        "<p>The scalar product of these means and the curve "
        r"\(0.5^\tau\) are references only. Neither measured vector norm must "
        "follow that reference.</p></section>"
    )


def _training_section(result: GradientFlowExperimentResult) -> str:
    rows = "".join(_training_row(case) for case in result.cases)
    return (
        "<section><h2>Training and per-position loss</h2>"
        "<p>The first figure shows validation history for every fixed gap. The "
        "second shows each reproduction position after training. The dashed "
        "horizontal line is the memoryless reference.</p>"
        f"{_training_interpretation(result)}"
        "<table><thead><tr><th>Gap</th><th>Arm</th><th>Parameters</th>"
        "<th>Initial loss</th><th>Trained loss</th><th>Trained accuracy</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></section>"
    )


def _training_interpretation(result: GradientFlowExperimentResult) -> str:
    """Explain the observed learning patterns without using formulas."""
    if not {20, 50, 100, 200}.issubset(result.settings.gaps):
        return (
            "<p><strong>How to read the results:</strong> a downward history "
            "shows learning. A flat history near the dashed line indicates "
            "memoryless behavior. In the per-position figure, lower points mean "
            "better reproduction of that symbol.</p>"
        )
    gap20 = _gap_cases(result, 20)
    lstm = next(case for case in gap20 if case.kind == "lstm")
    rnn_losses = [case.trained_validation.loss for case in gap20 if case.kind == "rnn"]
    return (
        "<p><strong>What we observe at gap 20:</strong> the LSTM reaches "
        f"validation loss {lstm.trained_validation.loss:.6f} and accuracy "
        f"{100 * lstm.trained_validation.accuracy:.2f}%. Both RNN losses remain "
        f"near {rnn_losses[0]:.6f} and {rnn_losses[1]:.6f}. The LSTM therefore "
        "shows clear learning while the RNNs remain close to memoryless guessing "
        "at this snapshot.</p>"
        "<p>The history also shows a long plateau before the LSTM improves. A "
        "plateau is not proof that learning is impossible; it shows the delay "
        "under this budget.</p>"
        "<p><strong>At gaps 50, 100, and 200:</strong> all arms remain near the "
        "memoryless loss after 5,000 updates. The per-position panels make this "
        "clear at every reproduced symbol. The negative result is part of the "
        "experiment: we cannot claim long-gap task learning from gradient curves "
        "alone.</p>"
        "<p>The table below gives the exact values behind these statements.</p>"
    )


def _training_row(case: GradientFlowCaseResult) -> str:
    return (
        f"<tr><td>{case.gap}</td><td>{escape(_arm_name(case))}</td>"
        f"<td>{case.parameter_count}</td><td>{case.initial_validation.loss:.6f}</td>"
        f"<td>{case.trained_validation.loss:.6f}</td>"
        f"<td>{100 * case.trained_validation.accuracy:.2f}%</td></tr>"
    )


def _audit_section(result: GradientFlowExperimentResult) -> str:
    rows = "".join(_audit_row(case) for case in result.cases)
    return (
        "<section><h2>Gradient and gate audit</h2>"
        "<p>The full-state figure contains all gaps. The cell-path figure gives "
        "the longest-gap before/after comparison. The forget-gate figure uses "
        "the per-time mean defined above; step zero is the delimiter. Displayed "
        "long curves are uniformly pruned with preserved endpoints. Stored "
        "numerical arrays remain complete.</p>"
        f"<p>Only the log figures replace exact zeros with {DISPLAY_ZERO_FLOOR:.0e}. "
        "Tables retain numerical outcomes without that plotting floor.</p>"
        f"{_audit_interpretation(result)}"
        "<table><thead><tr><th>Gap</th><th>Arm</th>"
        "<th>Initial full gradient at lag=gap</th>"
        "<th>Trained full gradient</th><th>Trained direct cell path</th>"
        "<th>Float64 trained full gradient</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></section>"
    )


def _audit_interpretation(result: GradientFlowExperimentResult) -> str:
    """Give a plain-language reading of the longest production audit."""
    if 200 not in result.settings.gaps:
        return (
            "<p><strong>How to read the audit:</strong> a steeper downward slope "
            "means faster gradient decay. A flatter LSTM curve means better "
            "preservation. In the gate panels, a higher value retains more old "
            "cell information. Vertical drops at the plotting floor are numerical "
            "underflow events, not claims of an exact mathematical zero.</p>"
        )
    gap200 = _gap_cases(result, 200)
    default = next(case for case in gap200 if case.initialization == "default")
    orthogonal = next(case for case in gap200 if case.initialization == "orthogonal")
    lstm = next(case for case in gap200 if case.kind == "lstm")
    assert isinstance(lstm.initial_audit, LSTMGradientAudit)
    assert isinstance(lstm.trained_audit, LSTMGradientAudit)
    initial = lstm.initial_audit
    trained = lstm.trained_audit
    default_audit = default.trained_verification or default.trained_audit
    orthogonal_audit = orthogonal.trained_verification or orthogonal.trained_audit
    memorize_length = result.settings.memorize_length
    initial_mean = _mean_gap_gate(initial, memorize_length)
    trained_mean = _mean_gap_gate(trained, memorize_length)
    return (
        "<p><strong>What the long-gap curves mean:</strong> after 200 backward "
        "steps, the default and orthogonal RNN ratios are only "
        f"{_format_number(_full_curve(default_audit)[200])} and "
        f"{_format_number(_full_curve(orthogonal_audit)[200])}. "
        "The LSTM ratio is "
        f"{_format_number(trained.relative_cell_gradients[200])}. The LSTM value "
        "is small in absolute terms, but it is vastly larger than either RNN "
        "value. This is direct evidence that the cell path crosses the blank gap "
        "more effectively.</p>"
        "<p>The trained LSTM full and direct values are "
        f"{_format_number(trained.relative_cell_gradients[200])} and "
        f"{_format_number(trained.direct_cell_path_gradients[200])}. Their close "
        "agreement supports the direct cell path as the dominant explanation at "
        "this blank-gap lag. In contrast, the product of mean gates is "
        f"{_format_number(trained.mean_gate_products[200])}. Averaging the gates "
        "first hides the high-retention components that carry the vector norm.</p>"
        f"<p>The mean forget activation changes from {initial_mean:.3f} to "
        f"{trained_mean:.3f}. It does not need to approach one everywhere. The "
        "gate curve shows the average behavior; the full/direct agreement shows "
        "the resulting mechanism.</p>"
    )


def _mean_gap_gate(audit: LSTMGradientAudit, memorize_length: int) -> float:
    values = audit.mean_forget_gates[
        memorize_length + 1 : memorize_length + audit.gap + 1
    ]
    return sum(values) / len(values)


def _audit_row(case: GradientFlowCaseResult) -> str:
    lag = case.gap
    initial = _full_curve(case.initial_audit)[lag]
    trained = _full_curve(case.trained_audit)[lag]
    direct = (
        _format_number(case.trained_audit.direct_cell_path_gradients[lag])
        if isinstance(case.trained_audit, LSTMGradientAudit)
        else "—"
    )
    verification = (
        _format_number(_full_curve(case.trained_verification)[lag])
        if case.trained_verification is not None
        else "not run"
    )
    return (
        f"<tr><td>{case.gap}</td><td>{escape(_arm_name(case))}</td>"
        f"<td>{_format_number(initial)}</td><td>{_format_number(trained)}</td>"
        f"<td>{direct}</td><td>{verification}</td></tr>"
    )


def _verification_section(result: GradientFlowExperimentResult) -> str:
    enabled = result.settings.verification_dtype is not None
    return (
        "<section><h2>Numerical verification</h2>"
        "<p>Longest-gap initial and trained float64 verification: "
        f"<strong>{enabled}</strong>. "
        "The same float32 model and generated batch are converted to float64. "
        "Autograd uses the selected dtype; all norm calculations use float64. "
        "This distinguishes numerical underflow from the underlying trend.</p>"
        "<p><strong>In plain language:</strong> a float32 zero can mean that the "
        "computer cannot represent a very small number. Repeating the same audit "
        "in float64 gives the number more room. A nonzero result confirms that "
        "the recurrent trend continues beyond the float32 zero.</p></section>"
    )


def _limitations_section() -> str:
    return (
        "<section><h2>What we can and cannot conclude</h2><div class='note'>"
        "<ul>"
        "<li><strong>Supported:</strong> the vanilla RNN gradients decay "
        "exponentially in the investigated cases, while the LSTM retains much "
        "more gradient through its cell path.</li>"
        "<li><strong>Mechanism:</strong> close full/direct agreement at measured "
        "blank-gap lags supports the forget-gate path as the explanation. It is "
        "not an assumption imposed on the plot.</li>"
        "<li><strong>Not established:</strong> better gradient flow does not "
        "guarantee task learning. At gap 200, every investigated arm remained "
        "near memoryless loss after 5,000 updates.</li>"
        "<li><strong>Initialization:</strong> orthogonality applies only before "
        "training. It does not guarantee a better trained model or a decaying "
        "trained curve.</li>"
        "<li><strong>Gates:</strong> near-one means and a delimiter dip are not "
        "universal properties. We report the measured curves instead.</li>"
        "<li><strong>Scope:</strong> these observations belong to this task, "
        "seed, and budget. They are not model-performance acceptance thresholds "
        "or proof that longer-gap learning is impossible.</li>"
        "</ul>"
        "<p>The approved visual investigation is retained at "
        "<code>.internal/investigations/gradient-flow-audit/index.html</code>. "
        "It contains controlled animations and the same measurement definitions."
        "</p></div></section>"
    )


def _training_figure(result: GradientFlowExperimentResult) -> FigureModel:
    figure, axes = _panel_figure(result.settings.gaps)
    for axis, gap in zip(axes, result.settings.gaps, strict=True):
        for case in _gap_cases(result, gap):
            steps = [point.step for point in case.history]
            losses = [point.validation.loss for point in case.history]
            x, y = _prune(steps, losses, result.settings.figure_max_points)
            axis.plot(x, y, linewidth=2, label=_arm_name(case), color=_case_color(case))
        axis.axhline(
            copy_memoryless_loss(result.settings.symbol_count),
            color="#4b5563",
            linestyle="--",
            linewidth=2,
        )
        axis.set(xlabel=f"Optimizer update — gap {gap}", ylabel="Validation loss")
        axis.grid(alpha=0.2)
    for axis in axes[1::2]:
        axis.set_ylabel("")
    _add_legend(figure, axes[-1])
    return FigureModel(
        figure=figure,
        artifact_name=FIGURE_STEMS[0],
        caption=(
            "Figure 1 — Matched training histories. Each panel is one fixed gap; "
            "lines show validation loss for the three arms and the dashed line "
            "is ln(8). A downward curve shows learning. A flat curve near the "
            "dashed line indicates memoryless behavior. In production, the LSTM "
            "leaves the baseline at gap 20, while the longer-gap histories remain "
            "near it. No internal titles are used; the gap appears in each x label."
        ),
    )


def _per_position_figure(result: GradientFlowExperimentResult) -> FigureModel:
    figure, axes = _panel_figure(result.settings.gaps)
    positions = list(range(1, result.settings.memorize_length + 1))
    for axis, gap in zip(axes, result.settings.gaps, strict=True):
        for case in _gap_cases(result, gap):
            axis.plot(
                positions,
                case.trained_validation.per_position_loss,
                linewidth=2,
                markersize=7,
                marker="o",
                label=_arm_name(case),
                color=_case_color(case),
            )
        axis.axhline(
            copy_memoryless_loss(result.settings.symbol_count),
            color="#4b5563",
            linestyle="--",
            linewidth=2,
        )
        axis.set(
            xlabel=f"Reproduction position — gap {gap}",
            xticks=positions,
        )
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Trained cross-entropy")
    _add_legend(figure, axes[-1])
    return FigureModel(
        figure=figure,
        artifact_name=FIGURE_STEMS[1],
        caption=(
            "Figure 2 — Per-position validation loss after training. Each panel "
            "uses one fixed gap. The dashed line is the closed-form memoryless "
            "loss ln(8); all ten reproduction positions are shown. A point below "
            "the dashed line means better-than-memoryless reproduction at that "
            "position. Differences between positions reveal where memory succeeds "
            "or fails instead of hiding everything in one average."
        ),
    )


def _state_gradient_figure(result: GradientFlowExperimentResult) -> FigureModel:
    figure, axes = _panel_figure(result.settings.gaps)
    for axis, gap in zip(axes, result.settings.gaps, strict=True):
        for case in _gap_cases(result, gap):
            if case.kind == "lstm":
                _plot_curve(
                    axis,
                    _full_curve(case.initial_audit),
                    label="LSTM before training",
                    color=INITIAL_COLOR,
                    limit=result.settings.figure_max_points,
                )
            _plot_curve(
                axis,
                _full_curve(case.trained_audit),
                label=_arm_name(case),
                color=_case_color(case),
                limit=result.settings.figure_max_points,
            )
        _style_log_axis(axis, f"Lag τ — gap {gap}")
    for axis in axes[1::2]:
        axis.set_ylabel("")
    _add_legend(figure, axes[-1])
    return FigureModel(
        figure=figure,
        artifact_name=FIGURE_STEMS[2],
        caption=(
            "Figure 3 — Full relative state- and cell-gradient norms on a log "
            "scale. Read the slope: a steep downward line means rapid decay, "
            "while a flatter line preserves more gradient. RNNs are after "
            "training; training does not preserve orthogonality. LSTM "
            "before/after curves use the same fixed batch. Lag zero is the last "
            "blank state before reproduction. Vertical drops into the bottom "
            "floor are numerical underflow events. Only display values use the "
            "disclosed zero floor."
        ),
    )


def _cell_path_figure(result: GradientFlowExperimentResult) -> FigureModel:
    gap = max(result.settings.gaps)
    case = next(item for item in _gap_cases(result, gap) if item.kind == "lstm")
    figure = plt.figure(figsize=(12, 6), FigureClass=_SvgTextFigure)
    axes = figure.subplots(1, 2, sharey=True)
    for axis, audit, phase in (
        (axes[0], case.initial_audit, "before training"),
        (axes[1], case.trained_audit, "after training"),
    ):
        assert isinstance(audit, LSTMGradientAudit)
        _plot_curve(
            axis,
            audit.relative_cell_gradients,
            label="Full cell gradient",
            color=ARM_COLORS["lstm"],
            limit=result.settings.figure_max_points,
        )
        _plot_curve(
            axis,
            audit.direct_cell_path_gradients,
            label="Direct cell-path term",
            color=DIRECT_COLOR,
            linestyle="--",
            limit=result.settings.figure_max_points,
        )
        _plot_curve(
            axis,
            audit.mean_gate_products,
            label="Product of mean gates",
            color=SCALAR_COLOR,
            linestyle="-.",
            limit=result.settings.figure_max_points,
        )
        lags = list(range(len(audit.relative_cell_gradients)))
        reference = [0.5**lag for lag in lags]
        _plot_curve(
            axis,
            reference,
            label="0.5^tau reference",
            color="#4b5563",
            linestyle=":",
            limit=result.settings.figure_max_points,
        )
        _style_log_axis(axis, f"Lag τ — {phase}")
    _add_legend(figure, axes[-1], bottom=0.3)
    return FigureModel(
        figure=figure,
        artifact_name=FIGURE_STEMS[3],
        caption=(
            f"Figure 4 — Longest-gap ({gap}) LSTM cell audit before and after "
            "training. The full cell gradient and vector-valued direct cell-path "
            "term are distinct. Overlap after training supports the direct path "
            "as the main explanation of the measured blank-gap gradient. The "
            "scalar product of mean gates and 0.5^tau are references, not "
            "required agreement conditions. A flatter direct curve after "
            "training shows that the highway strengthens; it is not simply "
            "assumed from the LSTM equations."
        ),
    )


def _forget_gate_figure(result: GradientFlowExperimentResult) -> FigureModel:
    figure, axes = _panel_figure(result.settings.gaps)
    memorize_length = result.settings.memorize_length
    for axis, gap in zip(axes, result.settings.gaps, strict=True):
        case = next(item for item in _gap_cases(result, gap) if item.kind == "lstm")
        for audit, label, color, style in (
            (case.initial_audit, "Before training", INITIAL_COLOR, "-"),
            (case.trained_audit, "After training", ARM_COLORS["lstm"], "-"),
        ):
            assert isinstance(audit, LSTMGradientAudit)
            values = audit.mean_forget_gates
            steps = list(range(gap + 1))
            gates = [values[memorize_length]] + list(
                values[memorize_length + 1 : memorize_length + gap + 1]
            )
            x, y = _prune(steps, gates, result.settings.figure_max_points)
            axis.plot(x, y, linewidth=2, linestyle=style, label=label, color=color)
        axis.set(
            xlabel=f"Blank-gap step — gap {gap}",
            ylim=(0, 1.03),
        )
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Mean forget activation")
    _add_legend(figure, axes[-1])
    return FigureModel(
        figure=figure,
        artifact_name=FIGURE_STEMS[4],
        caption=(
            "Figure 5 — Mean forget-gate activation at each time step, averaged "
            "over batch and hidden components. A higher curve retains more old "
            "cell information; a lower curve forgets more. Each panel is one "
            "fixed gap, and step zero is the delimiter. Variation over time is "
            "expected. The average can hide specialist high-retention components, "
            "so the gate curve must be read together with the direct-path audit. "
            "Near-one gates and a delimiter dip are observations rather than "
            "required outcomes."
        ),
    )


def _panel_figure(gaps: tuple[int, ...]) -> tuple[Figure, tuple[Axes, ...]]:
    rows = math.ceil(len(gaps) / 2)
    figure = plt.figure(figsize=(12, 4.7 * rows), FigureClass=_SvgTextFigure)
    grid = figure.subplots(rows, 2, squeeze=False)
    axes = tuple(grid.flat[: len(gaps)])
    for unused in grid.flat[len(gaps) :]:
        unused.remove()
    figure.subplots_adjust(hspace=0.42, wspace=0.2, bottom=0.12)
    return figure, axes


def _plot_curve(
    axis: Axes,
    curve: Sequence[float],
    *,
    label: str,
    color: str,
    limit: int,
    linestyle: str = "-",
) -> None:
    lags = list(range(len(curve)))
    displayed = [
        value if value > 0 or math.isnan(value) else DISPLAY_ZERO_FLOOR
        for value in curve
    ]
    x, y = _prune(lags, displayed, limit)
    axis.plot(
        x,
        y,
        linewidth=2,
        linestyle=linestyle,
        color=color,
        label=label,
    )


def _style_log_axis(axis: Axes, xlabel: str) -> None:
    axis.set_yscale("log")
    axis.set(xlabel=xlabel, ylim=(DISPLAY_ZERO_FLOOR, 10))
    axis.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    axis.grid(alpha=0.2, which="major")
    axis.set_ylabel("Relative gradient norm")


def _add_legend(figure: Figure, axis: Axes, *, bottom: float = 0.2) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    figure.legend(
        unique.values(),
        unique.keys(),
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    figure.subplots_adjust(bottom=bottom)


def _prune(
    x: list[float] | list[int], y: list[float] | list[int], limit: int
) -> tuple[list[float] | list[int], list[float] | list[int]]:
    if len(x) <= limit:
        return x, y
    indices = sorted(
        {round(index * (len(x) - 1) / (limit - 1)) for index in range(limit)}
    )
    return [x[index] for index in indices], [y[index] for index in indices]


def _gap_cases(
    result: GradientFlowExperimentResult, gap: int
) -> tuple[GradientFlowCaseResult, ...]:
    return tuple(case for case in result.cases if case.gap == gap)


def _full_curve(audit: AnyGradientAudit) -> tuple[float, ...]:
    if isinstance(audit, RNNGradientAudit):
        return audit.relative_state_gradients
    return audit.relative_cell_gradients


def _case_color(case: GradientFlowCaseResult) -> str:
    if case.kind == "lstm":
        return ARM_COLORS["lstm"]
    return ARM_COLORS[case.initialization]


def _arm_name(case: GradientFlowCaseResult) -> str:
    if case.kind == "lstm":
        return "LSTM"
    return "Default RNN" if case.initialization == "default" else "Orthogonal RNN"


def _format_number(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.4e}"
