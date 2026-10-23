"""VNN — Variable Nearest Neighbors (método proposto na tese).

Escore de vizinhança média:

    s_k(x) = (1/k) * sum_{j=1..k} || x - nn_j(x) ||,

com nn_j(x) o j-ésimo vizinho mais próximo de x entre as amostras normais
de treino. O tamanho de vizinhança k* é determinado pelos próprios dados
por um critério de parada sobre a variação relativa do escore:

    r_k = |s_{k+1} - s_k| / s_k  <  delta   ->   k* = k.

Três modos de seleção estão disponíveis:

* ``"global"`` (padrão): aplica o critério à média, sobre o treino
  (deixe-um-fora), de s_k; produz um único k* para o conjunto;
* ``"local"``: aplica o critério a cada amostra avaliada, gerando k*(x)
  próprio — a vizinhança varia ponto a ponto;
* ``"dispersao"``: escolhe k* quando o desvio padrão dos escores normais
  de treino se estabiliza (variação relativa < delta).

A busca de vizinhos usa kd-tree (scikit-learn ``NearestNeighbors``).
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .base import DetectorNovidade

_EPS = 1e-12


def _medias_cumulativas(dist: np.ndarray) -> np.ndarray:
    """s_k para k = 1..K a partir das distâncias ordenadas (n, K)."""
    return np.cumsum(dist, axis=1) / np.arange(1, dist.shape[1] + 1)


def primeiro_estavel(curva: np.ndarray, delta: float, k_min: int) -> int:
    """Menor k >= k_min com variação relativa |c_{k+1}-c_k|/c_k < delta.

    ``curva[i]`` corresponde a k = i + 1. Se nenhum k satisfizer, devolve o
    maior k avaliado.
    """
    c = np.asarray(curva, dtype=float)
    r = np.abs(np.diff(c)) / (np.abs(c[:-1]) + _EPS)
    for i in range(k_min - 1, len(r)):
        if r[i] < delta:
            return i + 1
    return len(c)


class DetectorVNN(DetectorNovidade):
    nome = "VNN"

    def __init__(self, delta: float = 0.015, k_min: int = 2, k_max: int = 50,
                 modo: str = "global", percentil_limiar: float = 95.0,
                 cv_referencia: int = 0):
        super().__init__(percentil_limiar, cv_referencia)
        if modo not in {"global", "local", "dispersao"}:
            raise ValueError("modo deve ser 'global', 'local' ou 'dispersao'")
        if not 0 < delta < 1:
            raise ValueError("delta deve estar em (0, 1)")
        self.delta, self.k_min, self.k_max, self.modo = delta, k_min, k_max, modo

    def _ajustar(self, X):
        self.k_max_ = int(min(self.k_max, len(X) - 1))
        self.k_min_ = int(min(self.k_min, self.k_max_))
        self.nn_ = NearestNeighbors(n_neighbors=self.k_max_ + 1,
                                    algorithm="kd_tree").fit(X)
        d, _ = self.nn_.kneighbors(X)
        S = _medias_cumulativas(d[:, 1:])          # exclui o próprio ponto
        self.curva_media_ = S.mean(axis=0)
        self.curva_desvio_ = S.std(axis=0)

        if self.modo == "global":
            self.k_estrela_ = primeiro_estavel(self.curva_media_, self.delta,
                                               self.k_min_)
        elif self.modo == "dispersao":
            self.k_estrela_ = primeiro_estavel(self.curva_desvio_, self.delta,
                                               self.k_min_)
        else:  # local
            ks = np.array([primeiro_estavel(s, self.delta, self.k_min_) for s in S])
            self.k_estrela_ = int(np.round(np.median(ks)))
            self.k_estrela_treino_ = ks
            return S[np.arange(len(S)), ks - 1]
        return S[:, self.k_estrela_ - 1]

    def _distancias(self, X):
        d, _ = self.nn_.kneighbors(np.asarray(X, dtype=float),
                                   n_neighbors=self.k_max_)
        return d

    def score_samples(self, X):
        S = _medias_cumulativas(self._distancias(X))
        if self.modo == "local":
            ks = np.array([primeiro_estavel(s, self.delta, self.k_min_) for s in S])
            self.k_estrela_ultimo_ = ks
            return S[np.arange(len(S)), ks - 1]
        return S[:, self.k_estrela_ - 1]

    def curva_k(self):
        """(k, média e desvio de s_k no treino) — útil para a figura de k*."""
        k = np.arange(1, len(self.curva_media_) + 1)
        return k, self.curva_media_, self.curva_desvio_
