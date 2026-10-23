"""SVDD (Support Vector Data Description) com núcleo RBF.

Com núcleo RBF, K(x, x) = 1 e o dual do SVDD,

    max  sum_i a_i K_ii - sum_ij a_i a_j K_ij
    s.a. sum_i a_i = 1,  0 <= a_i <= C,

reduz-se a  min a^T K a, que é exatamente o dual da One-Class SVM de
Schölkopf com nu = 1 / (n C). Resolve-se, portanto, pelo solver da
OneClassSVM (libsvm) e os multiplicadores são renormalizados para soma 1.
A partir deles calcula-se a distância ao centro da hiperesfera:

    d^2(x) = 1 - 2 sum_i a_i K(x_i, x) + sum_ij a_i a_j K_ij,

e o raio R^2 = d^2 avaliada nos vetores de suporte não limitados.
O escore de novidade é d^2(x) - R^2.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import OneClassSVM

from .base import DetectorNovidade


class DetectorSVDD(DetectorNovidade):
    nome = "SVDD"

    def __init__(self, C: float | None = None, sigma: float | None = None,
                 fracao_fora: float = 0.05, percentil_limiar: float = 95.0,
                 cv_referencia: int = 0):
        """
        C : limite superior dos multiplicadores. Se None, usa-se
            C = 1 / (n * fracao_fora).
        sigma : largura do núcleo RBF. Se None, heurística da mediana das
            distâncias entre pares de amostras normais.
        """
        super().__init__(percentil_limiar, cv_referencia)
        self.C, self.sigma, self.fracao_fora = C, sigma, fracao_fora

    def _ajustar(self, X):
        n = len(X)
        self.sigma_ = self.sigma or float(np.median(pdist(X))) or 1.0
        self.gamma_ = 1.0 / (2.0 * self.sigma_ ** 2)
        C = self.C if self.C is not None else 1.0 / (n * self.fracao_fora)
        nu = float(np.clip(1.0 / (n * C), 1.0 / n, 1.0))
        self.C_, self.nu_ = 1.0 / (n * nu), nu

        ocsvm = OneClassSVM(kernel="rbf", gamma=self.gamma_, nu=nu,
                            tol=1e-6).fit(X)
        alfa = np.abs(ocsvm.dual_coef_.ravel())
        alfa = alfa / alfa.sum()
        self.vetores_suporte_ = X[ocsvm.support_]
        self.alfa_ = alfa
        K = rbf_kernel(self.vetores_suporte_, gamma=self.gamma_)
        self._termo_const = float(alfa @ K @ alfa)

        d2_sv = self._dist2(self.vetores_suporte_)
        livres = alfa < (self.C_ - 1e-8)
        self.R2_ = float(np.mean(d2_sv[livres]) if livres.any() else np.max(d2_sv))
        return self.score_samples(X)

    def _dist2(self, X):
        Kx = rbf_kernel(np.asarray(X, dtype=float), self.vetores_suporte_,
                        gamma=self.gamma_)
        return 1.0 - 2.0 * Kx @ self.alfa_ + self._termo_const

    def score_samples(self, X):
        return self._dist2(X) - self.R2_
