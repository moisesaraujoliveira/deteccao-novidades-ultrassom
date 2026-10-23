"""LOF (Local Outlier Factor) em modo de detecção de novidade.

Incluído como referência conceitual do VNN (ambos baseados em vizinhança).
Escore = LOF (valores > 1 indicam densidade local inferior à dos vizinhos).
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from .base import DetectorNovidade


class DetectorLOF(DetectorNovidade):
    nome = "LOF"

    def __init__(self, n_vizinhos: int = 20, percentil_limiar: float = 95.0,
                 cv_referencia: int = 0):
        super().__init__(percentil_limiar, cv_referencia)
        self.n_vizinhos = n_vizinhos

    def _ajustar(self, X):
        k = int(min(self.n_vizinhos, len(X) - 1))
        self.modelo_ = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(X)
        # negative_outlier_factor_ é calculado sem o próprio ponto
        return -self.modelo_.negative_outlier_factor_

    def score_samples(self, X):
        return -self.modelo_.score_samples(np.asarray(X, dtype=float))
