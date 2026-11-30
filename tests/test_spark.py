from sapr.spark import get_spark


def test_spark_session_runs():
    assert get_spark("t").range(10).count() == 10
