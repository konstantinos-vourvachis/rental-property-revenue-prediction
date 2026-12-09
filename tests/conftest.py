import pytest

from rental_revenue.schema import to_frame
from rental_revenue.synthetic import generate


@pytest.fixture(scope="session")
def records():
    return generate(n_properties=60, seed=7)


@pytest.fixture(scope="session")
def frame(records):
    return to_frame(records)
