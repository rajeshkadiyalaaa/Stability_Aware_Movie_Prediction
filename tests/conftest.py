import pytest


@pytest.fixture(scope="session")
def spark():
    from sapr.spark import get_spark
    return get_spark("tests", driver_mem="2g")
