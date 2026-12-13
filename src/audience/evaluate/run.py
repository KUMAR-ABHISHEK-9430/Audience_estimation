"""Run every evaluation that has its inputs: fusion, reach estimates, forecasts."""

from __future__ import annotations

from audience.common.config import Settings
from audience.common.io import join, read_table
from audience.common.logging import get_logger

log = get_logger(__name__)


def run(settings: Settings) -> None:
    """Score fusion (if fused), the reach estimates and forecasts, then the effect of weighting."""
    from audience.evaluate import estimates, fusion, weighting

    try:
        read_table(join(settings.paths.results, "device_persons"))
    except (FileNotFoundError, OSError):
        log.warning("no fusion results: fusion evaluation skipped")
    else:
        fusion.run(settings)
    estimates.run(settings)
    weighting.run(settings)


def main(argv: list[str] | None = None) -> None:
    """Console entry point: ``audience-evaluate --scale 0.01``."""
    from audience.common.cli import main_for

    main_for(run, "audience-evaluate", "Score fusion, estimates and forecasts against truth.", argv)
