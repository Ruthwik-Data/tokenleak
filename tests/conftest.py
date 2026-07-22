import pytest
from tokenleak.pricing import load_pricing


@pytest.fixture
def pricing():
    return load_pricing()
