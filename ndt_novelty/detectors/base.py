"""Interface comum dos detectores de novidade.

Convenção: ``score_samples`` devolve escores em que valores MAIORES indicam
MAIOR grau de novidade. O limiar é o percentil ``percentil_limiar`` dos
escores de treino (todos normais); com 95, a taxa nominal de falso alarme
é 5 %.

Para métodos de vizinhança, os escores de treino são calculados em regime
"deixe-um-fora" (o próprio ponto é excluído da sua vizinhança); caso
contrário o limiar ficaria artificialmente baixo.

Opcionalmente (``cv_referencia = k > 1``), os escores de referência de
qualquer detector são obtidos por validação cruzada interna sobre os
normais de treino (cada amostra é pontuada por um modelo que não a viu).
O padrão (0) reproduz o protocolo da tese: limiar sobre os escores do
próprio ajuste.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np
from sklearn.model_selection import KFold


class DetectorNovidade(ABC):
    nome: str = "base"

    def __init__(self, percentil_limiar: float = 95.0, cv_referencia: int = 0):
        self.percentil_limiar = percentil_limiar
        self.cv_referencia = cv_referencia

    # -- a implementar -------------------------------------------------
    @abstractmethod
    def _ajustar(self, X: np.ndarray) -> np.ndarray:
        """Ajusta o modelo e devolve os escores de treino (não enviesados)."""

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Escores de novidade para novas amostras."""

    # -- comum -----------------------------------------------------------
    def fit(self, X_normal: np.ndarray) -> "DetectorNovidade":
        X_normal = np.asarray(X_normal, dtype=float)
        if X_normal.ndim != 2 or len(X_normal) < 3:
            raise ValueError("fit requer matriz (n>=3, d) de amostras normais.")
        escores = np.asarray(self._ajustar(X_normal), dtype=float)
        if self.cv_referencia and self.cv_referencia > 1:
            escores = self._referencia_cv(X_normal)
        self.escores_treino_ = escores
        self.limiar_ = float(np.percentile(self.escores_treino_,
                                           self.percentil_limiar))
        return self

    def _referencia_cv(self, X: np.ndarray) -> np.ndarray:
        oof = np.empty(len(X))
        kf = KFold(self.cv_referencia, shuffle=True, random_state=0)
        for tr, te in kf.split(X):
            clone = copy.deepcopy(self)
            clone.cv_referencia = 0
            clone.fit(X[tr])
            oof[te] = clone.score_samples(X[te])
        return oof

    def predict(self, X: np.ndarray) -> np.ndarray:
        """1 = novidade, 0 = normal."""
        self._checar()
        return (self.score_samples(X) > self.limiar_).astype(int)

    def escore_calibrado(self, X: np.ndarray) -> np.ndarray:
        """Escore em [0, 1] pela FDA empírica dos escores normais de treino.

        Torna comparáveis escores de detectores com escalas distintas;
        é a entrada do Fuzzy e do ensemble.
        """
        self._checar()
        return calibrar_ecdf(self.escores_treino_, self.score_samples(X))

    def _checar(self):
        if not hasattr(self, "limiar_"):
            raise RuntimeError(f"{self.nome}: detector não ajustado.")

    def __repr__(self) -> str:
        params = {k: v for k, v in self.__dict__.items() if not k.endswith("_")}
        return f"{type(self).__name__}({params})"


def calibrar_ecdf(referencia: np.ndarray, valores: np.ndarray) -> np.ndarray:
    """FDA empírica dos escores normais, em [0, 1).

    Dentro da faixa de referência: p = posição / (n + 1). Acima do máximo
    normal, a última fração 1/(n+1) é preenchida por uma cauda exponencial
    (escala = desvio padrão da referência), o que mantém a ordenação entre
    amostras muito anômalas — sem isso, todas empatariam em n/(n+1) e a
    fusão perderia poder discriminante.
    """
    ref = np.sort(np.asarray(referencia, dtype=float))
    v = np.asarray(valores, dtype=float)
    n = len(ref)
    p = np.searchsorted(ref, v, side="right") / (n + 1.0)
    escala = float(np.std(ref)) or 1.0
    acima = v > ref[-1]
    p[acima] = (n + 1.0 - np.exp(-(v[acima] - ref[-1]) / escala)) / (n + 1.0)
    return p
