import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def nuvens():
    """Normais em torno da origem; novidades deslocadas."""
    rng = np.random.default_rng(1)
    normal = rng.normal(0, 1, (200, 5))
    teste_normal = rng.normal(0, 1, (100, 5))
    novidade = rng.normal(4, 1, (100, 5))
    return normal, teste_normal, novidade
