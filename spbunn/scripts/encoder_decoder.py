"""Train the no-attention English-to-Russian encoder-decoder."""

import hydra
import matplotlib.pyplot as plt
from omegaconf import DictConfig

from spbunn.encoder_decoder.pipeline import (
    evaluate_encoder_decoder_experiment,
    produce_encoder_decoder_input,
)
from spbunn.reporting import ReportWriter
from spbunn.reporting.encoder_decoder import build_encoder_decoder_report
from spbunn.utils.common import get_config_path


@hydra.main(
    version_base="1.3",
    config_path=str(get_config_path()),
    config_name="config_encoder_decoder",
)
def encoder_decoder(cfg: DictConfig) -> None:
    """Train, select the best validation checkpoint, and write the report."""
    experiment = produce_encoder_decoder_input(cfg)
    result = evaluate_encoder_decoder_experiment(experiment)
    report = build_encoder_decoder_report(
        result,
        title=cfg.report.title,
        artifact_name=cfg.report.artifact_name,
        architecture_figure_name=cfg.report.architecture_figure_name,
        training_figure_name=cfg.report.training_figure_name,
        gradients_figure_name=cfg.report.gradients_figure_name,
    )
    try:
        ReportWriter(cfg.result_dir).write(report)
    finally:
        for figure in report.figures:
            plt.close(figure.figure)


if __name__ == "__main__":
    encoder_decoder()  # pylint: disable=no-value-for-parameter
