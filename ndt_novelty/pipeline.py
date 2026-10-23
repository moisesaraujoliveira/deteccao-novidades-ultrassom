"""Cadeia completa: sinal bruto -> características reduzidas -> detectores.

Ordem da cadeia (igual à da tese):

    normalização component-wise -> filtragem DWT (db3, 3 níveis, limiar
    universal) -> FFT/Hann + envoltória de Hilbert + estatísticas de ordem
    superior + pacotes wavelet -> padronização + PCA (com resíduo)

Todas as etapas com parâmetros estimados são ajustadas apenas com os sinais
normais do treino do fold corrente.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np

from .detectors import (DetectorFuzzy, DetectorKMeans, DetectorLOF,
                        DetectorSVDD, DetectorVNN)
from .ensemble import EnsembleNovidade
from .features import (ConfigCaracteristicas, ExtratorCaracteristicas,
                       RedutorPCA)
from .preprocessing import FiltroDWT, NormalizadorComponentWise


@dataclass
class ConfigCadeia:
    normalizar_por_sinal: bool = False
    wavelet: str = "db3"
    nivel_dwt: int = 3
    caracteristicas: ConfigCaracteristicas = field(default_factory=ConfigCaracteristicas)
    variancia_pca: float = 0.95
    residuo_pca: bool = True

    @classmethod
    def de_dict(cls, d: dict) -> "ConfigCadeia":
        d = dict(d)
        car = d.pop("caracteristicas", {}) or {}
        for k in ("banda_hz", "banda_relativa"):
            if car.get(k) is not None:
                car[k] = tuple(car[k])
        return cls(caracteristicas=ConfigCaracteristicas(**car), **d)

    def para_dict(self) -> dict:
        return asdict(self)


class CadeiaProcessamento:
    def __init__(self, fs: float, config: ConfigCadeia | None = None):
        self.fs = fs
        self.config = config or ConfigCadeia()

    def fit(self, X_normal: np.ndarray) -> "CadeiaProcessamento":
        c = self.config
        self.norm_ = NormalizadorComponentWise(por_sinal=c.normalizar_por_sinal)
        self.dwt_ = FiltroDWT(c.wavelet, c.nivel_dwt)
        self.extrator_ = ExtratorCaracteristicas(self.fs, c.caracteristicas)
        self.pca_ = RedutorPCA(c.variancia_pca, c.residuo_pca)

        Z = self.dwt_.transform(self.norm_.fit_transform(X_normal))
        F = self.extrator_.fit_transform(Z)
        self.pca_.fit(F)
        return self

    def caracteristicas(self, X: np.ndarray) -> np.ndarray:
        """Características antes do PCA (para análise exploratória)."""
        return self.extrator_.transform(self.dwt_.transform(self.norm_.transform(X)))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca_.transform(self.caracteristicas(X))

    def fit_transform(self, X_normal):
        return self.fit(X_normal).transform(X_normal)


# ------------------------------------------------------------ fábricas
PARAMETROS_PADRAO = {
    "K-means": {"k_max": 10, "n_init": 50},
    "SVDD": {"fracao_fora": 0.05},
    "VNN": {"delta": 0.015, "k_min": 2, "k_max": 50, "modo": "global"},
    "LOF": {"n_vizinhos": 20},
    "Fuzzy": {"base": ["K-means", "SVDD", "VNN"]},
    "Ensemble": {"base": ["K-means", "SVDD", "VNN", "Fuzzy"],
                 "validador": "lstm", "beta": 0.5,
                 "parametros_validador": {"janela": 5, "epocas": 200}},
}

_SIMPLES = {"K-means": DetectorKMeans, "SVDD": DetectorSVDD,
            "VNN": DetectorVNN, "LOF": DetectorLOF}


def criar_detector(nome: str, parametros: dict | None = None,
                   percentil_limiar: float = 95.0, cv_referencia: int = 0):
    """Instancia um detector pelo nome usado na tese.

    Fuzzy e Ensemble criam instâncias NOVAS dos detectores-base listados em
    ``base`` — nada é compartilhado entre métodos ou entre folds.
    """
    p = copy.deepcopy(PARAMETROS_PADRAO.get(nome, {}))
    p.update(copy.deepcopy(parametros or {}))
    if nome in _SIMPLES:
        return _SIMPLES[nome](percentil_limiar=percentil_limiar,
                              cv_referencia=cv_referencia, **p)
    if nome in ("Fuzzy", "Ensemble"):
        base = [criar_detector(b, None, percentil_limiar, cv_referencia)
                for b in p.pop("base")]
    if nome == "Fuzzy":
        return DetectorFuzzy(base, percentil_limiar=percentil_limiar, **p)
    if nome == "Ensemble":
        return EnsembleNovidade(base, percentil_limiar=percentil_limiar, **p)
    raise ValueError(f"Detector desconhecido: {nome}. "
                     f"Opções: {sorted(PARAMETROS_PADRAO)}")
