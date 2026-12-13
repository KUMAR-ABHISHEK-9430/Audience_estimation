"""AWS Glue entry point: run one pipeline step from the installed ``audience`` package.

Glue passes job arguments as ``--name value`` pairs. This script turns them into the same
``AUDIENCE__...`` environment overrides used locally, so the code path on Glue is identical
to ``python -m audience.<step>`` on a laptop.

Job arguments:
    --step     weight | impute | features | fuse | reach
    --bucket   data bucket name (paths become s3://<bucket>/curated and s3://<bucket>/results)
    --scale    sample scale, e.g. 0.01
    --seed     random seed

The job's IAM role can read ``curated/`` and write ``results/`` but is denied ``truth/``, so
these steps cannot read the truth tables even by mistake.
"""

from __future__ import annotations

import os
import sys

STEPS = {
    "weight": "audience.weight.run",
    "impute": "audience.impute.run",
    "features": "audience.fuse.features",  # the Spark step: uses Glue's Spark session
    "fuse": "audience.fuse.run",
    "reach": "audience.estimate.digital",  # Spark
}


def parse_glue_args(argv: list[str], names: list[str]) -> dict[str, str]:
    """Read ``--name value`` pairs, using awsglue when available (on Glue) or argv otherwise."""
    try:
        from awsglue.utils import getResolvedOptions
    except ImportError:  # local testing without the Glue libraries
        getResolvedOptions = None
    if getResolvedOptions is not None:
        return getResolvedOptions(argv, names)
    out = {}
    for name in names:
        flag = f"--{name}"
        if flag not in argv:
            raise SystemExit(f"missing job argument {flag}")
        out[name] = argv[argv.index(flag) + 1]
    return out


def main(argv: list[str]) -> None:
    """Configure paths from job arguments and run the chosen step."""
    args = parse_glue_args(argv, ["step", "bucket", "scale", "seed"])
    if args["step"] not in STEPS:
        raise SystemExit(f"unknown step {args['step']!r}; choose from {sorted(STEPS)}")
    base = f"s3://{args['bucket']}"
    os.environ["AUDIENCE__PATHS__CURATED"] = f"{base}/curated"
    os.environ["AUDIENCE__PATHS__RESULTS"] = f"{base}/results"
    os.environ["AUDIENCE__AWS__PUBLISH_METRICS"] = "true"

    import importlib

    from audience.common.config import load_settings

    settings = load_settings(scale=float(args["scale"]), seed=int(args["seed"]))
    importlib.import_module(STEPS[args["step"]]).run(settings)


if __name__ == "__main__":
    main(sys.argv)
