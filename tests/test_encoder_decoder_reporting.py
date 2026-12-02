"""Encoder-decoder report content, escaping, and figure checks."""

from dataclasses import replace
from html import escape
from io import BytesIO

import matplotlib.pyplot as plt

from spbunn.encoder_decoder.training import TranslationExample
from spbunn.reporting.encoder_decoder import build_encoder_decoder_report
from tests.encoder_decoder_helpers import reduced_encoder_decoder_result


def _report(result=None, title="Test encoder-decoder"):
    return build_encoder_decoder_report(
        result or reduced_encoder_decoder_result(),
        title=title,
        artifact_name="test_encoder_decoder.html",
        architecture_figure_name="encoder_decoder_architecture",
        training_figure_name="encoder_decoder_training",
        gradients_figure_name="encoder_decoder_gradients",
    )


def test_report_contains_model_equations_history_samples_and_attribution() -> None:
    result = reduced_encoder_decoder_result()

    report = _report(result)
    html = report.html_content

    assert report.artifact_name == "test_encoder_decoder.html"
    assert tuple(figure.artifact_name for figure in report.figures) == (
        "encoder_decoder_architecture",
        "encoder_decoder_training",
        "encoder_decoder_gradients",
    )
    for content in (
        "No attention: one state carries the source sentence",
        "Teacher forcing is not the same as translation",
        "Checkpoint selection",
        "bm{h}",
        "bm{W}",
        "GRU",
        "attention weight",
        "Translations at intermediate checkpoints",
        "Shortest-input diagnostics",
        "Single-reference metric",
        "not a general-purpose system",
        "Test metrics are calculated only after selection",
        "CC-BY 2.0 France",
        "&amp;",
        result.corpus.source_sha256,
    ):
        assert content.lower() in html.lower(), content
    for epoch in (0, 1, 2):
        assert f"<h3>Epoch {epoch}</h3>" in html
    assert f"Trained behavior at epoch {result.training.best_epoch}" in html
    for example in result.training.translations + result.training.shortest_translations:
        assert escape(example.english) in html
        assert escape(example.attribution) in html
    plt.close("all")


def test_report_escapes_configurable_and_translation_text() -> None:
    original = reduced_encoder_decoder_result()
    malicious = TranslationExample(
        split="test",
        english="<script>alert('english')</script>",
        reference="<b>reference</b>",
        prediction="<img src=x>",
        attribution="CC-BY 2.0 (France) Attribution: a & b",
        exact_match=False,
    )
    training = replace(
        original.training,
        translations=(malicious,),
        shortest_translations=(malicious,),
    )
    result = replace(original, training=training)

    html = _report(result, title="<Test & report>").html_content

    assert "&lt;Test &amp; report&gt;" in html
    assert "<script>alert('english')</script>" not in html
    assert "<b>reference</b>" not in html
    assert "<img src=x>" not in html
    assert "a &amp; b" in html
    plt.close("all")


def test_architecture_diagram_is_svg_text_and_shows_no_attention_path() -> None:
    report = _report()
    model = report.figures[0]
    axis = model.figure.axes[0]
    text = "\n".join(item.get_text() for item in axis.texts)

    assert model.artifact_name == "encoder_decoder_architecture"
    assert model.caption.startswith("Figure 1")
    assert not axis.axison
    assert not axis.get_title()
    for content in (
        "Source\nBPE tokens",
        "Forward GRU",
        "Backward GRU",
        "Final states only",
        "Linear\n+ tanh",
        "GRU decoder",
        "Russian BPE",
        "teacher forcing",
        "greedy: previous",
        "Intermediate encoder outputs are discarded",
        "No attention path to the decoder",
    ):
        assert content in text, content
    assert len(axis.patches) >= 18
    buffer = BytesIO()
    model.figure.savefig(buffer, format="svg")
    svg = buffer.getvalue()
    assert b"<text" in svg
    assert len(svg) <= 102_400
    plt.close("all")


def test_figures_have_captions_selected_marker_fonts_and_local_svg_text() -> None:
    previous_font_size = plt.rcParams["font.size"]
    previous_svg_fonttype = plt.rcParams["svg.fonttype"]

    report = _report()

    assert plt.rcParams["font.size"] == previous_font_size
    for figure_index, figure_model in enumerate(report.figures[1:], start=1):
        assert figure_model.caption
        for axis in figure_model.figure.axes:
            assert axis.get_title() == ""
            assert axis.get_xlabel() == "Epoch"
            assert axis.get_ylabel()
            assert float(axis.xaxis.label.get_fontsize()) == 14
            assert float(axis.yaxis.label.get_fontsize()) == 14
            for tick in axis.get_xticklabels() + axis.get_yticklabels():
                assert float(tick.get_fontsize()) == 12
            assert any(line.get_linestyle() == "--" for line in axis.lines)
            for line in axis.lines:
                assert line.get_linewidth() >= 2
                if figure_index == 2:
                    assert len(line.get_xdata()) == 2
        for legend in figure_model.figure.legends:
            for text in legend.get_texts():
                assert float(text.get_fontsize()) == 12
    buffer = BytesIO()
    report.figures[0].figure.savefig(buffer, format="svg")
    assert b"<text" in buffer.getvalue()
    assert plt.rcParams["svg.fonttype"] == previous_svg_fonttype
    plt.close("all")
