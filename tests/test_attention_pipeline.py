"""Configuration and deterministic training-pipeline checks."""

import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch
from omegaconf import DictConfig

from spbunn.attention.pipeline import (
    evaluate_self_attention,
    produce_self_attention_input,
)
from spbunn.reporting import ReportWriter
from spbunn.scripts.self_attention import self_attention
from spbunn.utils.common import get_project_path
from tests.attention_dom import run_animation_dom_checks
from tests.attention_helpers import (
    compose_self_attention_config,
    reduced_self_attention_result,
)


def test_production_configuration_matches_investigated_model() -> None:
    settings = produce_self_attention_input(
        compose_self_attention_config("config_self_attention")
    )

    assert settings.data.ordinary_vocab_size == 32
    assert settings.data.minimum_prefix_length == 8
    assert settings.data.maximum_prefix_length == 16
    assert settings.model.d_model == 32
    assert settings.model.n_heads == 4
    assert settings.model.max_sequence_length == 33
    assert settings.training.steps == 3000
    assert settings.training.batch_size == 64
    assert settings.training.log_every == 250
    assert settings.evaluation.batch_size == 128
    assert settings.generalization.repeats == 4
    assert settings.report.artifact_name == "self_attention.html"


def test_reduced_training_is_deterministic_and_restores_global_rng() -> None:
    settings = produce_self_attention_input(compose_self_attention_config())
    state = torch.random.get_rng_state()

    first = evaluate_self_attention(settings)
    second = evaluate_self_attention(settings)

    assert torch.equal(torch.random.get_rng_state(), state)
    assert first.parameter_update_norm > 0
    assert first.parameter_count == second.parameter_count
    assert first.parameter_update_norm == second.parameter_update_norm
    assert first.final.metrics == second.final.metrics
    assert first.generalization.metrics == second.generalization.metrics
    assert [item.step for item in first.history] == [0, 2, 4, 6]
    assert first.previous_head.layer == 0
    assert first.induction_head.layer == 1
    assert len(first.copying) == 8
    assert len(first.ablations) == 5
    assert len(first.example.frames) >= 2


def test_reduced_result_fixture_is_complete() -> None:
    result = reduced_self_attention_result()

    assert result.parameter_update_norm > 0
    assert result.settings.model.max_sequence_length == 13
    assert result.final.metrics.repeat_loss > 0
    assert result.generalization.metrics.repeat_loss > 0
    assert 0 <= result.final.metrics.repeat_accuracy <= 1
    assert 0 <= result.generalization.metrics.repeat_accuracy <= 1


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("data.ordinary_vocab_size=3", "ordinary vocabulary size"),
        ("data.minimum_prefix_length=1", "minimum prefix length"),
        ("data.minimum_prefix_length=5", "maximum prefix length"),
        ("model.d_model=15", "divisible"),
        ("model.n_heads=0", "head count"),
        ("training.steps=0", "training step count"),
        ("training.batch_size=0", "training batch size"),
        ("training.learning_rate=0", "learning rate"),
        ("training.weight_decay=-0.1", "weight decay"),
        ("training.log_every=0", "checkpoint interval"),
        ("training.model_seed=-1", "model seed"),
        ("evaluation.batch_size=0", "evaluation batch size"),
        ("generalization.prefix_length=1", "generalization prefix length"),
        ("generalization.repeats=2", "generalization repeat count"),
        ("generalization.batch_size=0", "generalization evaluation batch size"),
        ("report.figure_max_points=1", "figure point limit"),
        ("report.animation_interval_ms=0", "animation interval"),
        ("report.title=''", "report title"),
        ("report.artifact_name=report.txt", "end with .html"),
    ],
)
def test_invalid_settings_are_rejected(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        produce_self_attention_input(
            compose_self_attention_config(overrides=[override])
        )


def test_executable_pipeline_writes_complete_offline_report(tmp_path: Path) -> None:
    run_directory = tmp_path / "run"
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(get_project_path()), environment.get("PYTHONPATH", "")])
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "spbunn.scripts.self_attention",
            "--config-name",
            "config_test_self_attention",
            f"hydra.run.dir={run_directory}",
            f"result_dir={run_directory}",
            "hydra.job.chdir=False",
        ],
        cwd=working_directory,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )

    report_path = run_directory / "test_self_attention.html"
    html = report_path.read_text(encoding="utf-8")
    assert 'id="mathjax-runtime"' in html
    assert re.search(r"<script\b[^>]*\bsrc=", html) is None
    assert "Animation 1" in html and "Animation 2" in html
    assert 'id="circuit-play"' in html and 'id="prediction-play"' in html
    run_animation_dom_checks(html)
    image_names = re.findall(r'<img src="([^"]+)"', html)
    assert len(image_names) == 4
    assert {Path(name).stem for name in image_names} == {
        "self_attention_accuracy",
        "self_attention_previous",
        "self_attention_induction",
        "self_attention_attention_maps",
    }
    for image_name in image_names[:3]:
        assert Path(image_name).suffix == ".svg"
    for image_name in image_names:
        image_path = run_directory / image_name
        assert image_path.is_file()
        assert image_path.suffix in {".svg", ".png"}
        alternative = ".png" if image_path.suffix == ".svg" else ".svg"
        assert not image_path.with_suffix(alternative).exists()
    assert not list(working_directory.glob("*.svg"))
    assert not list(working_directory.glob("*.png"))


def test_orchestrator_closes_figures_after_success(tmp_path: Path) -> None:
    cfg = compose_self_attention_config(overrides=[f"result_dir={tmp_path / 'run'}"])

    self_attention(cfg)

    assert not plt.get_fignums()


def test_orchestrator_closes_figures_after_writer_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg: DictConfig = compose_self_attention_config(
        overrides=[f"result_dir={tmp_path / 'run'}"]
    )

    def fail_write(self: ReportWriter, report: object) -> Path:
        del self, report
        raise RuntimeError("controlled writer failure")

    monkeypatch.setattr(ReportWriter, "write", fail_write)
    with pytest.raises(RuntimeError, match="controlled writer failure"):
        self_attention(cfg)
    assert not plt.get_fignums()
