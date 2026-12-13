import numpy as np

from audience.common.metrics import metric_data, publish


def test_metrics_are_not_sent_unless_enabled(monkeypatch):
    import sys

    from audience.common.config import load_settings

    monkeypatch.setitem(sys.modules, "boto3", None)  # importing boto3 would now fail
    publish(load_settings(env={}), "test", {"Rows": 3})  # must not import boto3


def test_metrics_are_sent_when_enabled(monkeypatch):
    import sys
    import types

    from audience.common.config import load_settings

    sent = {}

    class Client:
        def put_metric_data(self, **kw):
            sent.update(kw)

    monkeypatch.setitem(
        sys.modules, "boto3", types.SimpleNamespace(client=lambda *a, **k: Client())
    )
    s = load_settings(env={"AUDIENCE__AWS__PUBLISH_METRICS": "true"}, scale=0.01)
    publish(s, "weight", {"DesignEffect": 1.3})
    assert sent["Namespace"] == "AudienceEstimation"
    assert sent["MetricData"] == metric_data("weight", 0.01, {"DesignEffect": 1.3})
    assert np.isclose(sent["MetricData"][0]["Value"], 1.3)
