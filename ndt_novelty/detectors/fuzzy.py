"""Detector Fuzzy: fusão linguística de escores calibrados.

Cada detector-base fornece um escore calibrado p em [0, 1] (FDA empírica
dos escores normais de treino). O grau de novidade é descrito por cinco
termos linguísticos, associados às faixas

    Baixa [0,0; 0,2)   Moderada-baixa [0,2; 0,4)   Média [0,4; 0,6)
    Moderada-alta [0,6; 0,8)   Alta [0,8; 1,0]

As funções de pertinência são triangulares, com vértices em
0; 0,25; 0,5; 0,75; 1 (partição unitária: em cada p as pertinências somam 1).
Os vértices extremos ficam nas bordas do universo para que a
defuzzificação não sature — com vértices em 0,1 e 0,9, qualquer amostra
acima de 0,9 receberia o mesmo grau e o limiar do percentil 95 deixaria de
separar normais de novidades.

Agregação entre detectores (``agregacao``):

* ``"max"`` (padrão, Mamdani): para cada termo, a maior pertinência entre os
  detectores — basta um detector "acender" Alta para puxar o resultado;
* ``"media"``: média ponderada das pertinências.

Defuzzificação pelo centróide ponderado g = sum_j mu_j c_j / sum_j mu_j.
O termo linguístico final é obtido pela faixa em que g cai.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import DetectorNovidade, calibrar_ecdf

CONJUNTOS = ["Baixa", "Moderada-baixa", "Média", "Moderada-alta", "Alta"]
CENTROS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def pertinencias(p: np.ndarray) -> np.ndarray:
    """Matriz (n, 5) de pertinência aos cinco conjuntos linguísticos."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)[:, None]
    largura = CENTROS[1] - CENTROS[0]
    return np.clip(1.0 - np.abs(p - CENTROS) / largura, 0.0, 1.0)


def defuzzificar(mu: np.ndarray) -> np.ndarray:
    return (mu @ CENTROS) / (mu.sum(axis=1) + 1e-12)


def rotulo_linguistico(g: np.ndarray) -> list[str]:
    idx = np.clip((np.asarray(g) / 0.2).astype(int), 0, 4)
    return [CONJUNTOS[i] for i in idx]


class DetectorFuzzy(DetectorNovidade):
    nome = "Fuzzy"

    def __init__(self, detectores: Sequence[DetectorNovidade],
                 pesos: Sequence[float] | None = None, agregacao: str = "max",
                 percentil_limiar: float = 95.0, cv_referencia: int = 0):
        super().__init__(percentil_limiar, cv_referencia)
        if agregacao not in {"max", "media"}:
            raise ValueError("agregacao deve ser 'max' ou 'media'")
        self.agregacao = agregacao
        if not detectores:
            raise ValueError("Informe ao menos um detector-base.")
        self.detectores = list(detectores)
        self.pesos = pesos

    def _pesos(self):
        w = np.ones(len(self.detectores)) if self.pesos is None else np.asarray(self.pesos, float)
        return w / w.sum()

    def _fundir(self, P: np.ndarray) -> np.ndarray:
        """P: (n, m) escores calibrados dos m detectores."""
        M = np.stack([pertinencias(P[:, j]) for j in range(P.shape[1])])
        if self.agregacao == "max":
            mu = M.max(axis=0)
        else:
            mu = np.tensordot(self._pesos(), M, axes=1)
        return defuzzificar(mu)

    def _ajustar(self, X):
        # os detectores-base são sempre reajustados nos dados do fold atual,
        # evitando reaproveitar estado de outro fold
        for d in self.detectores:
            d.fit(X)
        P = np.column_stack([calibrar_ecdf(d.escores_treino_, d.escores_treino_)
                             for d in self.detectores])
        return self._fundir(P)

    def score_samples(self, X):
        P = np.column_stack([d.escore_calibrado(X) for d in self.detectores])
        return self._fundir(P)
