import pytest

from badminton_vision.synthetic import generate_match
from badminton_vision.types import Discipline


@pytest.fixture(scope="session")
def singles_match():
    return generate_match(Discipline.MS, n_rallies=15, seed=11)


@pytest.fixture(scope="session")
def mixed_match():
    return generate_match(Discipline.XD, n_rallies=15, seed=12)


@pytest.fixture(scope="session")
def doubles_match():
    return generate_match(Discipline.MD, n_rallies=15, seed=13)
