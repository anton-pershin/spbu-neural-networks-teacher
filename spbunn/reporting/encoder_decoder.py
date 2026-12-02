"""Educational HTML and figures for encoder-decoder training."""

from html import escape
from typing import Any, cast

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from spbunn.encoder_decoder.pipeline import EncoderDecoderExperimentResult
from spbunn.encoder_decoder.training import TrainingPoint, TranslationExample
from spbunn.reporting.models import FigureModel, ReportModel


class _SvgTextFigure(Figure):
    """Serialize figure labels as SVG text in a local plotting context."""

    def savefig(self, *args: Any, **kwargs: Any) -> Any:
        with plt.rc_context({"svg.fonttype": "none"}):
            return super().savefig(*args, **kwargs)


def build_encoder_decoder_report(
    result: EncoderDecoderExperimentResult,
    *,
    title: str,
    artifact_name: str,
    architecture_figure_name: str,
    training_figure_name: str,
    gradients_figure_name: str,
) -> ReportModel:
    """Build the complete report without writing artifacts."""
    sections = [
        "<style>section{margin:0 0 2rem}table{border-collapse:collapse;margin:1rem 0}"
        "th,td{padding:.4rem .65rem;border-bottom:1px solid #dce4ef;text-align:left}"
        "td.num,th.num{text-align:right}figcaption{max-width:75rem}"
        ".note{padding:.8rem 1rem;border-left:4px solid #1668b4;background:#edf5fb}"
        ".best{background:#ecfdf5}.failure{background:#fff7ed}"
        "code{overflow-wrap:anywhere}"
        "</style>",
        f"<h1>{escape(title)}</h1>",
        _overview(result),
        _model_section(),
        _training_section(result),
        _checkpoint_sections(result),
        _final_section(result),
        _limitations_section(result),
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
            _architecture_figure(architecture_figure_name),
            _training_figure(result, training_figure_name),
            _gradient_figure(result, gradients_figure_name),
        )
    return ReportModel(
        title=title,
        html_content="\n".join(sections),
        figures=figures,
        artifact_name=artifact_name,
    )


def _overview(result: EncoderDecoderExperimentResult) -> str:
    settings = result.settings
    corpus = result.corpus
    return (
        "<section><h2>What this experiment shows</h2>"
        "<p>This pipeline trains an encoder-decoder to translate short English "
        "sentences into Russian. It shows the model at several points during "
        "optimization and then evaluates the checkpoint that gives the best "
        "validation greedy exact match.</p>"
        "<div class='note'><strong>Scope.</strong> This is a teaching translator, "
        "not a general-purpose system. Inputs contain 2–5 English and 1–6 Russian "
        "word/punctuation tokens. Longer sentences are outside the investigated "
        "contract. Exact match uses one reference and can reject an acceptable "
        "alternative translation, so the examples are necessary evidence too.</div>"
        f"<p>The packaged corpus contains {len(corpus.training):,} training, "
        f"{len(corpus.validation):,} validation, and {len(corpus.test):,} test pairs. "
        f"The source and target model vocabularies contain "
        f"{len(corpus.source_tokenizer.tokens):,} and "
        f"{len(corpus.target_tokenizer.tokens):,} entries. The model has "
        f"{result.parameter_count:,} trainable parameters. Each language uses "
        f"{settings.limits.bpe_merges:,} training-only BPE merges.</p>"
        "<p>Records come from "
        "<a href='https://www.manythings.org/anki/'>ManyThings</a> "
        "and <a href='https://tatoeba.org/'>Tatoeba</a> under CC-BY 2.0 France. "
        "Every corpus row retains its contributor attribution. The sources warn "
        "that errors and ambiguous translations remain.</p>"
        f"<p>Packaged corpus SHA-256: <code>{corpus.source_sha256}</code>. "
        "Runs need no network access. Fixed English and Russian base alphabets "
        "allow every permitted character to be encoded; merge frequencies still "
        "come only from selected training text.</p></section>"
    )


def _model_section() -> str:
    return (
        "<section><h2>Model, training, and decoding</h2>"
        "<h3>No attention: one state carries the source sentence</h3>"
        "<p>The encoder reads the source BPE sequence in both directions. Only "
        "the final forward and backward states are retained. A linear bridge and "
        "a tanh transformation convert their concatenation into the initial "
        "decoder state. All intermediate encoder outputs are discarded. Figure 1 "
        "summarizes this state flow and the two decoder input modes.</p>"
        r"<p>In compact form, the bridge is \(\bm{h}^{d}_{0}=\tanh(\bm{W}_{c}"
        r"[\overrightarrow{\bm{h}}^{e}_{T};"
        r"\overleftarrow{\bm{h}}^{e}_{0}]+\bm{b}_{c})\). "
        r"The decoder then computes \(\bm{h}^{d}_{t}=\operatorname{GRU}_{d}"
        r"(\bm{E}_{y}\bm{y}_{t-1},\bm{h}^{d}_{t-1})\) and "
        r"\(p(\bm{y}_{t})=\operatorname{softmax}"
        r"(\bm{W}_{o}\bm{h}^{d}_{t}+\bm{b}_{o})\). "
        "There is no attention weight, context vector, or later read of encoder "
        "outputs. This is the information bottleneck illustrated by the experiment.</p>"
        "<h3>Teacher forcing is not the same as translation</h3>"
        "<p>During training, the decoder receives the reference token at every "
        "step. The loss is the mean negative log probability over non-PAD target "
        "BPE tokens, including EOS. During greedy translation, the decoder receives "
        "its own previous choice instead. PAD and BOS are suppressed, EOS ends the "
        "sequence, and a length limit prevents unbounded output. A model can "
        "therefore improve its teacher-forced loss while still producing a wrong "
        "free-running translation.</p>"
        "<p>Dropout is active during optimization and disabled during evaluation. "
        "Gradient norms are recorded before clipping. Exact match compares "
        "case-normalized Russian word/punctuation tokens and requires the same "
        "tokens in the same order and number. BPE is reconstructed before this "
        "comparison; spaces before punctuation are removed only for display.</p>"
        "<h3>Checkpoint selection</h3>"
        "<p>Validation exact match is measured after every epoch. The selected "
        "state has the highest value, with lower validation loss and then earlier "
        "epoch as tie-breakers. Test metrics are calculated only after selection. "
        "The selected epoch is an observation, not a required quality threshold.</p>"
        "</section>"
    )


def _training_section(result: EncoderDecoderExperimentResult) -> str:
    rows = "".join(
        _history_row(point, result.training.best_epoch)
        for point in result.training.history
    )
    best_loss = min(result.training.history, key=lambda point: point.validation.loss)
    return (
        "<section><h2>Behavior during training</h2>"
        "<p>The second figure separates teacher-forced loss from free-running "
        "validation exact match. The third shows optimization scale before "
        "gradient clipping. The table retains every epoch, including the initial "
        "untrained state.</p>"
        f"<p><strong>Observed selection:</strong> epoch {result.training.best_epoch} "
        f"has the best validation exact match. The lowest validation loss occurs "
        f"at epoch {best_loss.epoch}. These criteria need not select the same "
        "checkpoint because a model can distribute probability more confidently "
        "without changing its highest-probability output in the desired way.</p>"
        f"<p>Preprocessing took {result.preprocessing_seconds / 60:.2f} minutes in "
        f"this run. Recorded epoch time totaled {result.epoch_seconds / 60:.2f} "
        "minutes. These values describe one runtime and are not performance limits."
        "</p>"
        "<table><thead><tr><th>Epoch</th><th>Training loss</th>"
        "<th>Validation loss</th><th>Validation exact</th>"
        "<th>Mean pre-clip gradient</th><th>Maximum pre-clip gradient</th>"
        "<th>Seconds</th></tr></thead><tbody>"
        f"{rows}</tbody></table></section>"
    )


def _history_row(point: TrainingPoint, best_epoch: int) -> str:
    class_attribute = " class='best'" if point.epoch == best_epoch else ""
    return (
        f"<tr{class_attribute}><td>{point.epoch}</td>"
        f"<td class='num'>{_number(point.training_loss)}</td>"
        f"<td class='num'>{point.validation.loss:.6f}</td>"
        f"<td class='num'>{100 * point.validation.exact_match:.2f}%</td>"
        f"<td class='num'>{_number(point.gradient_norm_mean)}</td>"
        f"<td class='num'>{_number(point.gradient_norm_max)}</td>"
        f"<td class='num'>{point.seconds:.2f}</td></tr>"
    )


def _checkpoint_sections(result: EncoderDecoderExperimentResult) -> str:
    sections = [
        "<section><h2>Translations at intermediate checkpoints</h2>"
        "<p>These are the first three records from each split. Their order "
        "does not depend on output quality. Test translations are evidence "
        "only; aggregate test metrics are not used to select a checkpoint.</p>"
    ]
    for point in result.training.history:
        if point.translations:
            sections.append(
                f"<h3>Epoch {point.epoch}</h3>{_translation_table(point.translations)}"
            )
    sections.append("</section>")
    return "".join(sections)


def _final_section(result: EncoderDecoderExperimentResult) -> str:
    training = result.training
    rows = ""
    for name, metrics in (
        ("First training probe", training.training_probe),
        ("Validation", training.validation),
        ("Test", training.test),
    ):
        rows += (
            f"<tr><td>{name}</td><td class='num'>{metrics.pair_count:,}</td>"
            f"<td class='num'>{metrics.loss:.6f}</td>"
            f"<td class='num'>{100 * metrics.exact_match:.2f}%</td></tr>"
        )
    return (
        f"<section><h2>Trained behavior at epoch {training.best_epoch}</h2>"
        "<p>The following measurements and examples come from the selected "
        "validation-exact checkpoint. The training probe is only a deterministic "
        "subset of training data; validation and test use every configured row.</p>"
        "<table><thead><tr><th>Evaluation set</th><th>Pairs</th>"
        "<th>Teacher-forced BPE loss</th><th>Greedy exact match</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        "<h3>Fixed train, validation, and test examples</h3>"
        f"{_translation_table(training.translations)}"
        "<h3>Shortest-input diagnostics</h3>"
        "<p>One-word commands and statements can be ambiguous. These examples "
        "make failures visible instead of selecting only successful translations.</p>"
        f"{_translation_table(training.shortest_translations)}</section>"
    )


def _translation_table(examples: tuple[TranslationExample, ...]) -> str:
    rows = []
    for example in examples:
        row_class = "best" if example.exact_match else "failure"
        rows.append(
            f"<tr class='{row_class}'><td>{escape(example.split)}</td>"
            f"<td>{escape(example.english)}</td>"
            f"<td lang='ru'>{escape(example.prediction)}</td>"
            f"<td lang='ru'>{escape(example.reference)}</td>"
            f"<td>{'yes' if example.exact_match else 'no'}</td>"
            "<td><details><summary>CC-BY</summary>"
            f"{escape(example.attribution)}</details></td></tr>"
        )
    return (
        "<table><thead><tr><th>Split</th><th>English</th><th>Model Russian</th>"
        "<th>Reference Russian</th><th>Exact</th><th>Attribution</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _limitations_section(result: EncoderDecoderExperimentResult) -> str:
    exact = sum(example.exact_match for example in result.training.translations[3:])
    heldout = len(result.training.translations[3:])
    return (
        "<section><h2>How to interpret the evidence</h2><div class='note'><ul>"
        "<li><strong>Training dynamics:</strong> loss and exact match measure "
        "different behavior. Read both curves and the actual checkpoint outputs.</li>"
        "<li><strong>Information bottleneck:</strong> only the bridged final "
        "encoder state reaches the decoder. No attention mechanism is present.</li>"
        f"<li><strong>Observed examples:</strong> {exact} of {heldout} fixed "
        "held-out examples are exact at the selected checkpoint. Failures remain "
        "in the report and limit any quality claim.</li>"
        "<li><strong>Single-reference metric:</strong> exact match is not a "
        "complete assessment of adequacy or fluency. Non-exact output can be "
        "reasonable, and malformed output can still have a low loss.</li>"
        "<li><strong>Data and runtime:</strong> observations belong to this "
        "short-sentence corpus, seed, dropout schedule, and compute budget. They "
        "are not portable performance thresholds or a general-purpose translation "
        "claim.</li></ul></div></section>"
    )


def _architecture_figure(artifact_name: str) -> FigureModel:
    """Draw the complete final-state-only data flow without an attention path."""
    figure = plt.figure(figsize=(17, 8), FigureClass=_SvgTextFigure)
    axis = figure.add_subplot(111)
    axis.set(xlim=(0, 17), ylim=(0, 8))
    axis.axis("off")
    boxes = (
        (0.2, 4.5, 1.7, 1.2, "English\nsentence", "#e8eef7"),
        (2.3, 4.5, 1.7, 1.2, "Source\nBPE tokens", "#e8eef7"),
        (4.7, 5.9, 2.1, 1.1, "Forward GRU\nleft to right", "#ede9fe"),
        (4.7, 3.1, 2.1, 1.1, "Backward GRU\nright to left", "#ede9fe"),
        (
            7.6,
            4.5,
            2.0,
            1.2,
            "Final states only\nforward [T]\nbackward [0]",
            "#fef3c7",
        ),
        (10.2, 4.5, 1.5, 1.2, "Linear\n+ tanh", "#fef3c7"),
        (12.3, 4.5, 1.9, 1.2, "GRU decoder\nand readout", "#dcfce7"),
        (14.9, 4.5, 1.8, 1.2, "Russian BPE\nand text", "#dcfce7"),
        (10.2, 1.4, 1.5, 1.1, "Reference\ntokens", "#e8eef7"),
        (
            4.7,
            0.4,
            4.9,
            1.3,
            "Intermediate encoder outputs are discarded\n"
            "No attention path to the decoder",
            "#fff7ed",
        ),
    )
    for x, y, width, height, text, color in boxes:
        _architecture_box(axis, x, y, width, height, text, color)
    for start, end in (
        ((1.9, 5.1), (2.3, 5.1)),
        ((4.0, 5.1), (4.7, 6.4)),
        ((4.0, 5.1), (4.7, 3.7)),
        ((6.8, 6.4), (7.6, 5.4)),
        ((6.8, 3.7), (7.6, 4.8)),
        ((9.6, 5.1), (10.2, 5.1)),
        ((11.7, 5.1), (12.3, 5.1)),
        ((14.2, 5.1), (14.9, 5.1)),
    ):
        _architecture_arrow(axis, start, end)
    _architecture_arrow(axis, (11.0, 2.5), (12.5, 4.5), linestyle="--", color="#64748b")
    axis.text(
        11.1,
        3.25,
        "teacher forcing",
        ha="center",
        va="center",
        fontsize=13,
        color="#475569",
    )
    _architecture_arrow(
        axis,
        (13.8, 4.5),
        (12.8, 4.5),
        connection_style="arc3,rad=-0.55",
        color="#047857",
    )
    axis.text(
        13.4,
        2.65,
        "greedy: previous\nprediction",
        ha="center",
        va="center",
        fontsize=13,
        color="#047857",
    )
    axis.text(5.75, 7.45, "ENCODER", ha="center", fontsize=15, weight="bold")
    axis.text(13.25, 6.15, "DECODER", ha="center", fontsize=15, weight="bold")
    figure.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return FigureModel(
        figure=figure,
        artifact_name=artifact_name,
        caption=(
            "Figure 1 — Model architecture. Source BPE tokens enter forward and "
            "backward GRU encoders. Only their final states enter the linear/tanh "
            "bridge, which initializes the GRU decoder. Intermediate encoder "
            "outputs are discarded, and there is no attention connection. During "
            "training, the dashed path supplies reference tokens for teacher "
            "forcing. During greedy translation, the loop feeds back the previous "
            "prediction. The decoder produces Russian BPE tokens and reconstructed "
            "text."
        ),
    )


def _architecture_box(
    axis: Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    face_color: str,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=2,
        edgecolor="#334155",
        facecolor=face_color,
    )
    axis.add_patch(patch)
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=14,
        linespacing=1.35,
    )


def _architecture_arrow(
    axis: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    linestyle: str = "-",
    color: str = "#334155",
    connection_style: str = "arc3,rad=0",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=2,
        linestyle=linestyle,
        color=color,
        connectionstyle=connection_style,
    )
    axis.add_patch(arrow)


def _training_figure(
    result: EncoderDecoderExperimentResult, artifact_name: str
) -> FigureModel:
    history = result.training.history
    epochs = [point.epoch for point in history]
    figure = plt.figure(figsize=(12, 5.5), FigureClass=_SvgTextFigure)
    loss_axis, exact_axis = figure.subplots(1, 2)
    trained = history[1:]
    loss_axis.plot(
        [point.epoch for point in trained],
        [cast(float, point.training_loss) for point in trained],
        label="Training mini-batch mean",
        color="#2563eb",
        linewidth=2,
    )
    loss_axis.plot(
        epochs,
        [point.validation.loss for point in history],
        label="Validation, teacher forced",
        color="#dc2626",
        linewidth=2,
    )
    _mark_best(loss_axis, result.training.best_epoch)
    loss_axis.set(xlabel="Epoch", ylabel="BPE-token cross-entropy")
    loss_axis.grid(alpha=0.2)
    exact_axis.plot(
        epochs,
        [100 * point.validation.exact_match for point in history],
        label="Validation greedy exact match",
        color="#1668b4",
        linewidth=2,
    )
    _mark_best(exact_axis, result.training.best_epoch)
    exact_axis.set(xlabel="Epoch", ylabel="Exact match (%)")
    exact_axis.grid(alpha=0.2)
    _figure_legend(figure, loss_axis)
    return FigureModel(
        figure=figure,
        artifact_name=artifact_name,
        caption=(
            "Figure 2 — Training loss, teacher-forced validation loss, and "
            "free-running validation exact match. The green vertical line marks "
            "the selected best-exact checkpoint. Falling loss can coexist with "
            "unchanged or falling exact match because greedy decoding feeds back "
            "the model's own tokens. The curves make that distinction visible."
        ),
    )


def _gradient_figure(
    result: EncoderDecoderExperimentResult, artifact_name: str
) -> FigureModel:
    trained = result.training.history[1:]
    figure = plt.figure(figsize=(9, 5.5), FigureClass=_SvgTextFigure)
    axis = figure.subplots()
    axis.plot(
        [point.epoch for point in trained],
        [cast(float, point.gradient_norm_mean) for point in trained],
        label="Epoch mean",
        color="#1668b4",
        linewidth=2,
    )
    axis.plot(
        [point.epoch for point in trained],
        [cast(float, point.gradient_norm_max) for point in trained],
        label="Maximum mini-batch norm",
        color="#e76f51",
        linewidth=2,
    )
    _mark_best(axis, result.training.best_epoch)
    axis.set(xlabel="Epoch", ylabel="Pre-clip global gradient norm")
    axis.grid(alpha=0.2)
    _figure_legend(figure, axis)
    return FigureModel(
        figure=figure,
        artifact_name=artifact_name,
        caption=(
            "Figure 3 — Global parameter-gradient norms measured before clipping "
            "to norm 1. The blue line averages mini-batch norms within each epoch; "
            "the orange line shows the maximum. The selected checkpoint is marked "
            "in green. These diagnostics expose scale changes without claiming "
            "that every peak is a numerical instability."
        ),
    )


def _mark_best(axis: Any, epoch: int) -> None:
    axis.axvline(
        epoch,
        color="#059669",
        linestyle="--",
        linewidth=2,
        label=f"Best exact, epoch {epoch}",
    )


def _figure_legend(figure: Figure, axis: Any) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    figure.legend(
        unique.values(), unique.keys(), loc="lower center", ncol=3, frameon=False
    )
    figure.subplots_adjust(bottom=0.25, wspace=0.25)


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.6f}"
