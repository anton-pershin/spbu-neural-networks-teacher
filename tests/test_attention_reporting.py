"""Educational report, figures, and offline-animation checks."""

import json
import re
from collections.abc import Sized
from dataclasses import replace
from typing import cast

import matplotlib.pyplot as plt

from spbunn.attention.pipeline import (
    evaluate_self_attention,
    produce_self_attention_input,
)
from spbunn.reporting.self_attention import FIGURE_STEMS, build_self_attention_report
from spbunn.reporting.self_attention_animation import _prediction_conclusion
from tests.attention_dom import run_animation_dom_checks
from tests.attention_helpers import (
    compose_self_attention_config,
    reduced_self_attention_result,
)


def test_report_contains_equations_results_animations_and_limits() -> None:
    result = reduced_self_attention_result()
    report = build_self_attention_report(result)
    try:
        assert report.artifact_name == "test_self_attention.html"
        assert tuple(figure.artifact_name for figure in report.figures) == FIGURE_STEMS
        html = report.html_content
        normalized_html = " ".join(html.split())
        for content in (
            "scaled dot-product self-attention",
            r"\bm{k}_i",
            r"\bm{q}_i",
            r"\bm{v}_i",
            "previous-token score",
            "induction score",
            "Output-value copying",
            "Full head-output ablations",
            "not an exact reproduction",
            "does not demonstrate",
            "K-composition",
            "Animation 1",
            "Animation 2",
            "All layer-2 heads ablated",
            "Previous-token head ablated",
            "direct contribution to target logit",
            "Conclusion from section 7",
            r"\bm{u}_y^T O_h\bm{o}_{t,h}",
            r"z_{t,y}^{\mathrm{no\ L2}}",
            r"\sum_{h=1}^{H}c_{t,h}(y)",
        ):
            assert content in normalized_html, content
        assert "<h2>8. Generalization" not in html
        assert "4-copy head scores" not in html
        assert "echo head" not in html.lower()
        normal_mean = sum(
            frame.target_probability for frame in result.example.frames
        ) / len(result.example.frames)
        no_induction_mean = sum(
            frame.without_induction_probability for frame in result.example.frames
        ) / len(result.example.frames)
        assert f"{100 * normal_mean:.2f}%" in html
        assert f"{100 * no_induction_mean:.2f}%" in html
        for name in ("circuit", "prediction"):
            for control in ("play", "pause", "prev", "next"):
                assert f'id="{name}-{control}"' in html
            assert f'id="{name}-status"' in html
            assert f'id="{name}-token-0"' in html
        for head in range(result.settings.model.n_heads):
            assert f'id="circuit-head-{head}-attention"' in html
            assert f'id="circuit-head-{head}-contribution"' in html
            assert f'id="prediction-head-{head}-contribution"' in html
        assert 'id="prediction-probability-body"' in html
        assert "setInterval" in html and "clearInterval" in html
        assert "replaceChildren" in html and "textContent" in html
        assert "<script src=" not in html
        assert all(figure.caption for figure in report.figures)
    finally:
        for figure in report.figures:
            plt.close(figure.figure)


def test_animation_payload_is_complete_and_dom_controls_work() -> None:
    result = reduced_self_attention_result()
    report = build_self_attention_report(result)
    try:
        match = re.search(r"const config = (.*);\n", report.html_content)
        assert match is not None
        payload = json.loads(match.group(1))
        assert payload["repeatStart"] == 4
        assert payload["interval"] == 100
        assert len(payload["tokens"]) == 7
        assert len(payload["frames"]) == 2
        assert len(payload["headNames"]) == 4
        for frame in payload["frames"]:
            assert len(frame["inductionAttention"]) == 4
            assert len(frame["headContributions"]) == 4
            assert 0 <= frame["targetProbability"] <= 1
            assert 0 <= frame["withoutInductionProbability"] <= 1
            assert 0 <= frame["withoutPreviousProbability"] <= 1
            assert frame["targetToken"] in {
                view["token"] for view in frame["probabilities"]
            }
        run_animation_dom_checks(report.html_content)
    finally:
        for figure in report.figures:
            plt.close(figure.figure)


def test_figures_use_readable_local_fonts_and_labels() -> None:
    previous_font_size = plt.rcParams["font.size"]
    previous_svg_fonttype = plt.rcParams["svg.fonttype"]
    report = build_self_attention_report(reduced_self_attention_result())
    try:
        assert plt.rcParams["font.size"] == previous_font_size
        assert plt.rcParams["svg.fonttype"] == previous_svg_fonttype
        accuracy, previous, induction, attention_maps = report.figures
        for figure in (accuracy, previous, induction):
            assert len(figure.figure.axes) == 1
            axis = figure.figure.axes[0]
            assert axis.get_title() == ""
            assert axis.get_ylabel() != "Cross-entropy (nats)"
            assert float(axis.xaxis.label.get_fontsize()) == 14
            assert float(axis.yaxis.label.get_fontsize()) == 14
            for tick in axis.get_xticklabels() + axis.get_yticklabels():
                assert float(tick.get_fontsize()) == 12
            assert axis.get_legend() is not None
            for line in axis.lines:
                assert line.get_linewidth() == 2
                assert len(cast(Sized, line.get_xdata())) <= 4
        assert accuracy.figure.axes[0].get_ylabel() == "Accuracy (%)"
        assert previous.figure.axes[0].get_ylabel() == "Mean attention weight"
        assert induction.figure.axes[0].get_ylabel() == "Mean attention weight"
        map_axes = [axis for axis in attention_maps.figure.axes if axis.get_title()]
        assert len(map_axes) == 8
        for axis in map_axes:
            assert "L" in axis.get_title()
            assert float(axis.xaxis.label.get_fontsize()) == 14
            assert float(axis.yaxis.label.get_fontsize()) == 14
            for tick in axis.get_xticklabels() + axis.get_yticklabels():
                assert float(tick.get_fontsize()) == 12
    finally:
        for figure in report.figures:
            plt.close(figure.figure)


def test_conclusion_branches_follow_measured_direction() -> None:
    result = reduced_self_attention_result()
    ordinary_vocab_size = result.settings.data.ordinary_vocab_size
    for positive in (True, False):
        frames = []
        for frame in result.example.frames:
            wrong_token = (frame.target_token + 1) % ordinary_vocab_size
            frames.append(
                replace(
                    frame,
                    target_probability=0.8 if positive else 0.1,
                    without_induction_probability=0.1 if positive else 0.8,
                    without_previous_probability=0.2 if positive else 0.9,
                    predicted_token=frame.target_token if positive else wrong_token,
                    without_induction_prediction=(
                        wrong_token if positive else frame.target_token
                    ),
                    without_previous_prediction=(
                        wrong_token if positive else frame.target_token
                    ),
                )
            )
        example = replace(result.example, frames=tuple(frames))
        ablations = list(result.ablations)
        ablations[0] = replace(
            ablations[0],
            metrics=replace(
                ablations[0].metrics,
                repeat_loss=0.2 if positive else 2.0,
                repeat_accuracy=0.9 if positive else 0.05,
            ),
        )
        ablations[3] = replace(
            ablations[3],
            metrics=replace(
                ablations[3].metrics,
                repeat_loss=2.0 if positive else 0.2,
                repeat_accuracy=0.05 if positive else 0.9,
            ),
        )

        html = _prediction_conclusion(example, tuple(ablations))

        if positive:
            assert "substantial causal contribution" in html
            assert "destroys the useful copying behavior" in html
            assert "does not support a positive" not in html
        else:
            assert "does not show a consistent positive causal contribution" in html
            assert "does not support a positive induction-head contribution" in html
            assert "destroys the useful copying behavior" not in html
            assert "reduces this to" not in html

    mixed_example = replace(
        result.example,
        frames=tuple(
            replace(
                frame,
                target_probability=0.1,
                without_induction_probability=0.8,
                without_previous_probability=0.9,
            )
            for frame in result.example.frames
        ),
    )
    mixed_ablations = list(result.ablations)
    mixed_ablations[0] = replace(
        mixed_ablations[0],
        metrics=replace(
            mixed_ablations[0].metrics, repeat_loss=0.2, repeat_accuracy=0.9
        ),
    )
    mixed_ablations[3] = replace(
        mixed_ablations[3],
        metrics=replace(
            mixed_ablations[3].metrics, repeat_loss=2.0, repeat_accuracy=0.05
        ),
    )

    mixed_html = _prediction_conclusion(mixed_example, tuple(mixed_ablations))

    assert "measurements are mixed" in mixed_html
    assert "do not support a simple causal conclusion" in mixed_html
    assert "does not support a positive induction-head contribution" not in mixed_html
    assert "destroys the useful copying behavior" not in mixed_html


def test_single_head_and_three_copy_configuration_builds_complete_report() -> None:
    settings = produce_self_attention_input(
        compose_self_attention_config(
            overrides=["model.n_heads=1", "generalization.repeats=3"]
        )
    )
    result = evaluate_self_attention(settings)

    report = build_self_attention_report(result)
    try:
        html = report.html_content
        assert "<h2>8. Generalization" not in html
        assert "sum of the 1 direct head contributions" in html
        assert "induction is not distributed" in html
        assert "single layer-2 head" in report.figures[2].caption
        assert "Several heads acquire" not in report.figures[2].caption
        map_axes = [axis for axis in report.figures[3].figure.axes if axis.get_title()]
        assert len(map_axes) == 2
        assert len(result.example.frames[0].head_target_logit_contributions) == 1
        run_animation_dom_checks(html)
    finally:
        for figure in report.figures:
            plt.close(figure.figure)
