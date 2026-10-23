"""Detector por agrupamento K-means.

Escore: distância euclidiana ao centróide mais próximo. O número de grupos
é escolhido pelo método do cotovelo (ponto de máxima distância à reta que
une os extremos da curva de inércia), salvo se ``n_grupos`` for fixado.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .base import DetectorNovidade


def cotovelo(inercias: np.ndarray, ks: np.ndarray) -> int:
    """K no "joelho" da curva de inércia (critério geométrico)."""
    if len(ks) < 3:
        return int(ks[0])
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (inercias - inercias.min()) / (np.ptp(inercias) + 1e-12)
    # distância à reta que liga (0, y0) a (1, y1)
    p0, p1 = np.array([0.0, y[0]]), np.array([1.0, y[-1]])
    d = p1 - p0
    dist = np.abs(d[0] * (y - p0[1]) - d[1] * (x - p0[0])) / np.linalg.norm(d)
    return int(ks[int(np.argmax(dist))])


class DetectorKMeans(DetectorNovidade):
    nome = "K-means"

    def __init__(self, n_grupos: int | None = None, k_max: int = 10,
                 n_init: int = 50, random_state: int = 0,
                 percentil_limiar: float = 95.0,
                 cv_referencia: int = 0):
        super().__init__(percentil_limiar, cv_referencia)
        self.n_grupos, self.k_max = n_grupos, k_max
        self.n_init, self.random_state = n_init, random_state

    def _ajustar(self, X):
        if self.n_grupos is None:
            ks = np.arange(1, min(self.k_max, len(X) - 1) + 1)
            inercias = np.array([
                KMeans(k, init="k-means++", n_init=10,
                       random_state=self.random_state).fit(X).inertia_
                for k in ks])
            self.k_ = cotovelo(inercias, ks)
            self.curva_inercia_ = (ks, inercias)
        else:
            self.k_ = int(self.n_grupos)
        self.modelo_ = KMeans(self.k_, init="k-means++", n_init=self.n_init,
                              random_state=self.random_state).fit(X)
        return self.score_samples(X)

    def score_samples(self, X):
        return self.modelo_.transform(np.asarray(X, dtype=float)).min(axis=1)
