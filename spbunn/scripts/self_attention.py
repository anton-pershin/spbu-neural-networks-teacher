"""Train and report the two-layer self-attention induction demonstration."""

import hydra
import matplotlib.pyplot as plt
from omegaconf import DictConfig

from spbunn.attention.pipeline import (
    evaluate_self_attention,
    produce_self_attention_input,
)
from spbunn.reporting import ReportWriter
from spbunn.reporting.self_attention import build_self_attention_report
from spbunn.utils.common import get_config_path


@hydra.main(
    version_base="1.3",
    config_path=str(get_config_path()),
    config_name="config_self_attention",
)
def self_attention(cfg: DictConfig) -> None:
    """Train the induction model and write its HTML report and figures."""
    settings = produce_self_attention_input(cfg)
    result = evaluate_self_attention(settings)
    report = build_self_attention_report(result)
    try:
        ReportWriter(cfg.result_dir).write(report)
    finally:
        for figure in report.figures:
            plt.close(figure.figure)


if __name__ == "__main__":
    self_attention()  # pylint: disable=no-value-for-parameter
