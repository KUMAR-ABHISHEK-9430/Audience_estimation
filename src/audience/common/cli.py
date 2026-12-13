"""Shared command line wrapper: ``--scale``, ``--seed`` and ``--config`` for every step."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from audience.common.config import Settings, load_settings


def parse_args(prog: str, description: str, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the flags every pipeline step accepts."""
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--scale", type=float, help="0.01 = 1%% sample, 1.0 = full size")
    parser.add_argument("--seed", type=int, help="random seed for a reproducible run")
    parser.add_argument(
        "--config", help="YAML settings file (default: the packaged src/audience/conf/default.yaml)"
    )
    return parser.parse_args(argv)


def main_for(
    run: Callable[[Settings], Any], prog: str, description: str, argv: list[str] | None = None
) -> Any:
    """Load settings (file, then env vars, then flags) and call ``run(settings)``."""
    args = parse_args(prog, description, argv)
    return run(load_settings(args.config, scale=args.scale, seed=args.seed))
