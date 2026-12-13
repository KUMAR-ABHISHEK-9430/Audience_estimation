"""Command line entry point for the generator."""

from __future__ import annotations

import argparse

from audience.common.config import load_settings
from audience.generate.run import run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``--scale``, ``--seed`` and ``--config``."""
    parser = argparse.ArgumentParser(
        prog="audience-generate", description="Generate the synthetic audience tables."
    )
    parser.add_argument("--scale", type=float, help="0.01 = 1%% sample, 1.0 = full size")
    parser.add_argument("--seed", type=int, help="random seed for a reproducible run")
    parser.add_argument(
        "--config", help="YAML settings file (default: the packaged src/audience/conf/default.yaml)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load settings (file, then env vars, then flags) and run the generator."""
    args = parse_args(argv)
    settings = load_settings(args.config, scale=args.scale, seed=args.seed)
    run(settings)


if __name__ == "__main__":
    main()
