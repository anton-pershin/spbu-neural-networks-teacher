"""Configuration, executable pipeline, and orchestrator checks."""

import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from omegaconf import DictConfig

from spbunn.encoder_decoder import pipeline
from spbunn.encoder_decoder.pipeline import (
    evaluate_encoder_decoder_experiment,
    produce_encoder_decoder_input,
)
from spbunn.reporting import ReportWriter
from spbunn.scripts.encoder_decoder import encoder_decoder
from spbunn.utils.common import get_project_path
from tests.encoder_decoder_helpers import (
    assert_same_training,
    compose_encoder_decoder_config,
    reduced_encoder_decoder_result,
)


def test_production_and_reduced_configs_compose() -> None:
    production_cfg = compose_encoder_decoder_config("config_encoder_decoder")
    production = pipeline.parse_encoder_decoder_settings(production_cfg)
    reduced = produce_encoder_decoder_input(compose_encoder_decoder_config())

    assert isinstance(production_cfg, DictConfig)
    assert production_cfg.result_dir == production_cfg.hydra_dir
    assert production.limits.training_pairs == 40_000
    assert production.limits.validation_pairs == 1_000
    assert production.limits.test_pairs == 1_000
    assert production.limits.bpe_merges == 1_000
    assert production.embedding_size == 128
    assert production.hidden_size == 256
    assert production.dropout == 0.2
    assert production.training.epochs == 40
    assert production.training.checkpoint_epochs == (0, 1, 2, 4, 8, 12, 16, 20, 30, 40)
    assert reduced.corpus.source_sha256 == production.corpus_sha256
    assert len(reduced.corpus.training) == 64
    assert len(reduced.corpus.validation) == 16
    assert len(reduced.corpus.test) == 16
    assert reduced.settings.limits.bpe_merges == 20


def test_reduced_experiment_has_complete_histories_and_final_metrics() -> None:
    result = reduced_encoder_decoder_result()

    assert len(result.training.history) == 3
    assert [point.epoch for point in result.training.history] == [0, 1, 2]
    assert result.training.best_epoch in {0, 1, 2}
    assert result.training.validation.pair_count == 16
    assert result.training.test.pair_count == 16
    assert result.training.training_probe.pair_count == 16
    assert len(result.training.translations) == 9
    assert len(result.training.shortest_translations) == 9
    assert result.parameter_count > 0
    assert all(point.validation.loss > 0 for point in result.training.history)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (["corpus.training_pairs=0"], "training pair count"),
        (["corpus.validation_pairs=0"], "validation pair count"),
        (["corpus.test_pairs=0"], "test pair count"),
        (["corpus.bpe_merges=-1"], "BPE merge count"),
        (["model.embedding_size=1.5"], "finite integers"),
        (["model.hidden_size=0"], "hidden size"),
        (["model.dropout=-0.1"], "Dropout"),
        (["model.dropout=1"], "less than one"),
        (["model.dropout=nan"], "finite number"),
        (["training.epochs=0"], "epoch count"),
        (["training.batch_size=0"], "training batch size"),
        (["training.evaluation_batch_size=0"], "evaluation batch size"),
        (["training.learning_rate=0"], "learning rate"),
        (["training.gradient_clip=nan"], "gradient clip"),
        (["training.model_seed=-1"], "model seed"),
        (["training.data_seed=-1"], "data seed"),
        (["training.maximum_generated_tokens=0"], "maximum generated length"),
        (["training.training_probe_pairs=0"], "training-probe pair count"),
        (["training.torch_threads=0"], "PyTorch thread count"),
        (["training.checkpoint_epochs=[]"], "must begin with zero"),
        (["training.checkpoint_epochs=[1,2]"], "must begin with zero"),
        (["training.checkpoint_epochs=[0,1,1]"], "unique"),
        (["training.checkpoint_epochs=[0,2,1]"], "sorted"),
        (["training.checkpoint_epochs=[0,3]"], "exceeds the epoch count"),
    ],
)
def test_invalid_settings_are_rejected(overrides: list[str], message: str) -> None:
    cfg = compose_encoder_decoder_config(overrides=overrides)
    with pytest.raises(ValueError, match=message):
        pipeline.parse_encoder_decoder_settings(cfg)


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
            "spbunn.scripts.encoder_decoder",
            "--config-name",
            "config_test_encoder_decoder",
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

    report_path = run_directory / "test_encoder_decoder.html"
    html = report_path.read_text(encoding="utf-8")
    assert 'id="mathjax-runtime"' in html
    assert 'macros: {bm: ["\\\\boldsymbol{#1}", 1]}' in html
    assert re.search(r"<script\b[^>]*\bsrc=", html) is None
    assert "No attention: one state carries the source sentence" in html
    assert "Translations at intermediate checkpoints" in html
    assert "Trained behavior at epoch" in html
    image_names = re.findall(r'<img src="([^"]+)"', html)
    assert {Path(name).stem for name in image_names} == {
        "encoder_decoder_architecture",
        "encoder_decoder_training",
        "encoder_decoder_gradients",
    }
    for image_name in image_names:
        image_path = run_directory / image_name
        assert image_path.is_file()
        assert image_path.suffix in {".svg", ".png"}
        alternative = ".png" if image_path.suffix == ".svg" else ".svg"
        assert not image_path.with_suffix(alternative).exists()
    architecture = run_directory / "encoder_decoder_architecture.svg"
    assert architecture.is_file()
    assert 0 < architecture.stat().st_size <= 102_400
    assert not list(working_directory.glob("*.svg"))
    assert not list(working_directory.glob("*.png"))


def test_orchestrator_closes_figures_after_success(tmp_path: Path) -> None:
    cfg = compose_encoder_decoder_config(overrides=[f"result_dir={tmp_path / 'run'}"])

    encoder_decoder(cfg)

    assert not plt.get_fignums()


def test_orchestrator_closes_figures_after_writer_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = compose_encoder_decoder_config(overrides=[f"result_dir={tmp_path / 'run'}"])

    def fail_write(self: ReportWriter, report: object) -> Path:
        del self, report
        raise RuntimeError("controlled writer failure")

    monkeypatch.setattr(ReportWriter, "write", fail_write)
    with pytest.raises(RuntimeError, match="controlled writer failure"):
        encoder_decoder(cfg)
    assert not plt.get_fignums()


def test_repeated_reduced_experiment_is_deterministic() -> None:
    first = reduced_encoder_decoder_result()
    experiment = produce_encoder_decoder_input(compose_encoder_decoder_config())

    second = evaluate_encoder_decoder_experiment(experiment)

    assert_same_training(first.training, second.training)
