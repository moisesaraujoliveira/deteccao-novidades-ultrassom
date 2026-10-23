"""Ensemble multi-algorítmico com validação temporal.

Etapas:

1. cada detector-base (K-means, SVDD, VNN, Fuzzy, ...) é ajustado nos
   normais de treino;
2. os escores são calibrados em [0, 1] (FDA empírica dos normais);
3. a fusão instantânea é a média ponderada (ou máximo/mediana);
4. se houver validador temporal, as sequências ordenadas pela posição de
   varredura alimentam o validador (LSTM ou média móvel) e o escore final
   é  (1 - beta) * fusão + beta * escore_temporal;
5. o limiar é o percentil 95 dos escores finais de treino.

Sem posições de varredura, o ensemble opera apenas com a fusão instantânea.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .detectors.base import DetectorNovidade, calibrar_ecdf
from .temporal import criar_validador


def _ordenar_em_grupos(grupos, posicoes, n):
    """Lista de índices por grupo (varredura), ordenados pela posição."""
    grupos = np.zeros(n, dtype=int) if grupos is None else np.asarray(grupos)
    posicoes = np.arange(n) if posicoes is None else np.asarray(posicoes)
    saida = []
    for g in np.unique(grupos):
        idx = np.flatnonzero(grupos == g)
        saida.append(idx[np.argsort(posicoes[idx], kind="stable")])
    return saida


class EnsembleNovidade(DetectorNovidade):
    nome = "Ensemble"

    def __init__(self, detectores: Sequence[DetectorNovidade],
                 pesos: Sequence[float] | None = None, agregacao: str = "media",
                 validador: str | None = "lstm", beta: float = 0.5,
                 parametros_validador: dict | None = None,
                 percentil_limiar: float = 95.0):
        super().__init__(percentil_limiar)
        if agregacao not in {"media", "max", "mediana"}:
            raise ValueError("agregacao deve ser 'media', 'max' ou 'mediana'")
        self.detectores = list(detectores)
        self.pesos, self.agregacao = pesos, agregacao
        self.validador, self.beta = validador, beta
        self.parametros_validador = parametros_validador or {}

    # ------------------------------------------------------------------
    def _matriz_calibrada(self, X) -> np.ndarray:
        return np.column_stack([d.escore_calibrado(X) for d in self.detectores])

    def _fundir(self, P):
        if self.agregacao == "max":
            return P.max(axis=1)
        if self.agregacao == "mediana":
            return np.median(P, axis=1)
        w = np.ones(P.shape[1]) if self.pesos is None else np.asarray(self.pesos, float)
        return P @ (w / w.sum())

    def _combinar(self, P, grupos=None, posicoes=None):
        fundido = self._fundir(P)
        if self.validador_ is None:
            return fundido
        temporal = np.empty(len(P))
        for idx in _ordenar_em_grupos(grupos, posicoes, len(P)):
            temporal[idx] = self.validador_.escore(P[idx])
        return (1 - self.beta) * fundido + self.beta * temporal

    # ------------------------------------------------------------------
    def fit(self, X_normal, posicoes=None, grupos=None):
        self._pos_treino, self._grp_treino = posicoes, grupos
        return super().fit(X_normal)

    def _ajustar(self, X):
        for d in self.detectores:
            d.fit(X)
        P = np.column_stack([calibrar_ecdf(d.escores_treino_, d.escores_treino_)
                             for d in self.detectores])
        self.validador_ = criar_validador(self.validador, **self.parametros_validador)
        if self.validador_ is not None:
            seqs = [P[idx] for idx in
                    _ordenar_em_grupos(self._grp_treino, self._pos_treino, len(P))]
            self.validador_.fit(seqs)
        return self._combinar(P, self._grp_treino, self._pos_treino)

    def score_samples(self, X, posicoes=None, grupos=None):
        """Escore final. Para usar a validação temporal, informe a posição
        de varredura (e o identificador da varredura, se houver várias)."""
        return self._combinar(self._matriz_calibrada(X), grupos, posicoes)

    def predict(self, X, posicoes=None, grupos=None):
        self._checar()
        return (self.score_samples(X, posicoes, grupos) > self.limiar_).astype(int)

    def escores_base(self, X) -> dict[str, np.ndarray]:
        """Escores calibrados de cada detector-base (para diagnóstico)."""
        return {d.nome: d.escore_calibrado(X) for d in self.detectores}
