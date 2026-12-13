"""Send data-quality numbers from each step to CloudWatch, where alarms watch them.

Every step already checks its data and fails loudly. These metrics add a history: row
counts, panel size, weight spread and null rates over time, with alarms when one drifts out
of range (for example the panel shrinking, or one weight dominating). Nothing is sent unless
``aws.publish_metrics`` is true, so local runs and tests never touch AWS.
"""

from __future__ import annotations

from collections.abc import Mapping

from audience.common.config import Settings
from audience.common.logging import get_logger

log = get_logger(__name__)


def metric_data(step: str, scale: float, values: Mapping[str, float]) -> list[dict]:
    """Build the ``MetricData`` list for ``PutMetricData``.

    Each metric carries the dimension ``Scale`` so a 1% run and a full run have separate
    histories and separate alarm thresholds.

    Example:
        >>> metric_data("weight", 0.01, {"DesignEffect": 1.32})[0]["Dimensions"]
        [{'Name': 'Scale', 'Value': '0.01'}]
    """
    return [
        {
            "MetricName": name,
            "Dimensions": [{"Name": "Scale", "Value": f"{scale:g}"}],
            "Value": float(value),
            "Unit": "None",
        }
        for name, value in values.items()
    ]


def publish(settings: Settings, step: str, values: Mapping[str, float]) -> None:
    """Log the values and, if enabled, send them to CloudWatch.

    Args:
        settings: Project settings (``aws.publish_metrics``, namespace, region, scale).
        step: Pipeline step name, used in the log line.
        values: Metric name to value.
    """
    log.info("metrics %s: %s", step, {k: round(float(v), 4) for k, v in values.items()})
    if not settings.aws.publish_metrics:
        return
    import boto3

    client = boto3.client("cloudwatch", region_name=settings.aws.region)
    client.put_metric_data(
        Namespace=settings.aws.metrics_namespace,
        MetricData=metric_data(step, settings.scale, values),
    )
