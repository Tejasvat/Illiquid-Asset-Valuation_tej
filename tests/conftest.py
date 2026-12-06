from __future__ import annotations

import pytest

from scripts.make_sample import make_market, write_market


@pytest.fixture(scope="session")
def market(tmp_path_factory):
    """A small market generated fresh for this test session (never a committed fixture)."""
    directory = tmp_path_factory.mktemp("market")
    seed = 11
    data = make_market(seed=seed, n_govt=16, n_corp=240, n_book=180, n_large=0)
    write_market(data, directory)
    return directory, data


@pytest.fixture(scope="session")
def large_book(tmp_path_factory):
    directory = tmp_path_factory.mktemp("large")
    data = make_market(seed=29, n_govt=16, n_corp=240, n_book=120, n_large=5000)
    write_market(data, directory)
    return directory, data
