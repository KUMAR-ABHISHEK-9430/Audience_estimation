from pathlib import Path

import pytest

from audience.evaluate.dashboard import export, run_query, split_statements, view_names

ROOT = Path(__file__).resolve().parents[2]


class FakeAthena:
    """Records statements; every query succeeds except those containing 'broken'."""

    def __init__(self):
        self.sql = []

    def start_query_execution(self, QueryString, WorkGroup):  # noqa: N803 - boto3 names
        assert WorkGroup == "audience-estimation"
        self.sql.append(QueryString)
        return {"QueryExecutionId": str(len(self.sql))}

    def get_query_execution(self, QueryExecutionId):  # noqa: N803
        sql = self.sql[int(QueryExecutionId) - 1]
        state = "FAILED" if "broken" in sql else "SUCCEEDED"
        return {
            "QueryExecution": {
                "Status": {"State": state, "StateChangeReason": "syntax error"},
                "ResultConfiguration": {"OutputLocation": f"s3://b/athena/{QueryExecutionId}.csv"},
                "Statistics": {"DataScannedInBytes": 1000},
            }
        }


class FakeS3:
    def download_file(self, bucket, key, dest):
        Path(dest).write_text(f"{bucket}/{key}\n")


class FakeSession:
    def __init__(self):
        self.athena = FakeAthena()

    def client(self, name):
        return self.athena if name == "athena" else FakeS3()


def test_dashboard_sql_defines_the_views():
    statements = split_statements((ROOT / "sql" / "dashboard.sql").read_text())
    names = view_names(statements)
    assert len(names) == len(statements) == 6
    assert all(n.startswith("audience_results.dashboard_") for n in names)


def test_export_creates_then_downloads_each_view(tmp_path, tiny_settings):
    session = FakeSession()
    out = export(tiny_settings, ROOT / "sql" / "dashboard.sql", tmp_path, session=session)
    assert len(out) == 6
    assert sum(s.startswith("CREATE") for s in session.athena.sql) == 6
    assert session.athena.sql[-1] == "SELECT * FROM audience_results.dashboard_forecast"
    assert (tmp_path / "dashboard_forecast.csv").read_text().startswith("b/athena/")


def test_failed_query_raises_with_the_reason():
    with pytest.raises(RuntimeError, match="syntax error"):
        run_query(FakeAthena(), "SELECT broken", "audience-estimation", poll_seconds=0)
