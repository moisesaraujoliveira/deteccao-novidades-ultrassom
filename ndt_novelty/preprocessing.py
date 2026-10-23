"""Pré-processamento: normalização component-wise e filtragem por DWT.

Regra de projeto: tudo que é estimado a partir dos dados (médias, desvios)
é ajustado SOMENTE com sinais normais do conjunto de treino do fold.
"""
from __future__ import annotations

import numpy as np
import pywt


class NormalizadorComponentWise:
    """Normalização z-score por componente (índice de amostra temporal).

    Para cada instante n: x'[n] = (x[n] - mu[n]) / sigma[n], com mu e sigma
    estimados sobre os sinais normais de treino. Com ``por_sinal=True``,
    aplica antes uma normalização de amplitude por sinal (divisão pelo
    valor de pico absoluto), útil quando o ganho de aquisição varia.
    """

    def __init__(self, por_sinal: bool = False, eps: float = 1e-12):
        self.por_sinal = por_sinal
        self.eps = eps

    def _pre(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.por_sinal:
            pico = np.max(np.abs(X), axis=1, keepdims=True)
            X = X / np.maximum(pico, self.eps)
        return X

    def fit(self, X_normal: np.ndarray) -> "NormalizadorComponentWise":
        X = self._pre(X_normal)
        self.media_ = X.mean(axis=0)
        self.desvio_ = np.maximum(X.std(axis=0), self.eps)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "media_"):
            raise RuntimeError("Normalizador não ajustado: chame fit().")
        X = self._pre(X)
        if X.shape[1] != self.media_.shape[0]:
            raise ValueError("Comprimento do sinal diverge do usado no ajuste.")
        return (X - self.media_) / self.desvio_

    def fit_transform(self, X_normal: np.ndarray) -> np.ndarray:
        return self.fit(X_normal).transform(X_normal)


def limiar_universal(coef_detalhe_fino: np.ndarray, n: int) -> float:
    """Limiar universal de Donoho-Johnstone: sigma * sqrt(2 ln N).

    sigma é estimado de forma robusta pela mediana dos módulos dos
    coeficientes de detalhe do nível mais fino (MAD / 0,6745).
    """
    sigma = np.median(np.abs(coef_detalhe_fino)) / 0.6745
    return float(sigma * np.sqrt(2.0 * np.log(max(n, 2))))


def denoise_dwt(x: np.ndarray, wavelet: str = "db3", nivel: int = 3,
                modo: str = "soft") -> np.ndarray:
    """Remove ruído de um sinal 1D por limiarização de coeficientes DWT.

    Os coeficientes de aproximação são preservados; os de detalhe de todos
    os níveis são limiarizados com o limiar universal.
    """
    x = np.asarray(x, dtype=float)
    max_nivel = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    nivel = min(nivel, max_nivel)
    coefs = pywt.wavedec(x, wavelet, level=nivel)
    lam = limiar_universal(coefs[-1], len(x))
    coefs = [coefs[0]] + [pywt.threshold(c, lam, mode=modo) for c in coefs[1:]]
    return pywt.waverec(coefs, wavelet)[: len(x)]


class FiltroDWT:
    """Aplica :func:`denoise_dwt` linha a linha (sem parâmetros aprendidos)."""

    def __init__(self, wavelet: str = "db3", nivel: int = 3, modo: str = "soft"):
        self.wavelet, self.nivel, self.modo = wavelet, nivel, modo

    def fit(self, X=None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.vstack([denoise_dwt(x, self.wavelet, self.nivel, self.modo)
                          for x in X])

    def fit_transform(self, X):
        return self.transform(X)
