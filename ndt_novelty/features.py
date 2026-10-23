"""Extração de características multi-domínio e redução por PCA.

Blocos de características (todos opcionais via configuração):

* espectro FFT (janela de Hann) restrito a uma banda de interesse;
* envoltória pela Transformada de Hilbert;
* estatísticas de ordem superior no tempo;
* energias relativas de sub-bandas por pacotes wavelet.

A banda espectral pode ser dada em Hz ou relativa à frequência de pico
estimada nos sinais normais de treino (``banda_relativa``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_EPS = 1e-12


# ---------------------------------------------------------------- tempo
def estatisticas_ordem_superior(x: np.ndarray) -> np.ndarray:
    """RMS, fator de crista, fator de forma, assimetria, curtose, pico a pico."""
    x = np.asarray(x, dtype=float)
    rms = np.sqrt(np.mean(x ** 2))
    pico = np.max(np.abs(x))
    media_abs = np.mean(np.abs(x))
    return np.array([
        rms,
        pico / (rms + _EPS),            # fator de crista
        rms / (media_abs + _EPS),       # fator de forma
        skew(x),
        kurtosis(x, fisher=False),
        np.ptp(x),
    ])


NOMES_EOS = ["rms", "fator_crista", "fator_forma", "assimetria", "curtose",
             "pico_a_pico"]


# ------------------------------------------------------------- Hilbert
def envoltoria(x: np.ndarray) -> np.ndarray:
    """Envoltória |x + j H{x}| pelo sinal analítico."""
    return np.abs(hilbert(np.asarray(x, dtype=float)))


def caracteristicas_envoltoria(x: np.ndarray, fs: float) -> np.ndarray:
    """Descritores da envoltória: pico, instante do pico (µs), média, desvio,
    energia, largura a meia altura (µs), assimetria e curtose."""
    e = envoltoria(x)
    i_pico = int(np.argmax(e))
    pico = e[i_pico]
    acima = np.flatnonzero(e >= 0.5 * pico)
    largura = (acima[-1] - acima[0] + 1) / fs if acima.size else 0.0
    return np.array([
        pico,
        i_pico / fs * 1e6,
        e.mean(),
        e.std(),
        np.sum(e ** 2) / len(e),
        largura * 1e6,
        skew(e),
        kurtosis(e, fisher=False),
    ])


NOMES_ENV = ["env_pico", "env_t_pico_us", "env_media", "env_desvio",
             "env_energia", "env_fwhm_us", "env_assimetria", "env_curtose"]


# ----------------------------------------------------------------- FFT
def espectro_hann(x: np.ndarray, fs: float, n_fft: int = 2048):
    """Módulo do espectro unilateral com janela de Hann.

    Devolve (frequências em Hz, magnitudes)."""
    x = np.asarray(x, dtype=float)
    janela = np.hanning(len(x))
    X = np.fft.rfft(x * janela, n=max(n_fft, len(x)))
    f = np.fft.rfftfreq(max(n_fft, len(x)), d=1.0 / fs)
    return f, np.abs(X) / (janela.sum() / 2.0)


def _resumir_banda(mag: np.ndarray, n_bins: int) -> np.ndarray:
    partes = np.array_split(mag, n_bins)
    return np.array([p.mean() if p.size else 0.0 for p in partes])


# ------------------------------------------------------ pacotes wavelet
def energias_pacotes_wavelet(x: np.ndarray, wavelet: str = "db3",
                             nivel: int = 3) -> np.ndarray:
    """Energia relativa dos 2^nivel nós terminais (ordem de frequência)."""
    wp = pywt.WaveletPacket(np.asarray(x, dtype=float), wavelet,
                            mode="symmetric", maxlevel=nivel)
    nos = wp.get_level(nivel, order="freq")
    energias = np.array([np.sum(n.data ** 2) for n in nos])
    return energias / (energias.sum() + _EPS)


# ------------------------------------------------------------ extrator
@dataclass
class ConfigCaracteristicas:
    n_fft: int = 2048
    banda_hz: tuple[float, float] | None = None
    banda_relativa: tuple[float, float] | None = (0.4, 1.6)
    n_bins_espectro: int = 32
    usar_espectro: bool = True
    usar_envoltoria: bool = True
    usar_eos: bool = True
    usar_pacotes: bool = True
    wavelet_pacotes: str = "db3"
    nivel_pacotes: int = 3


class ExtratorCaracteristicas:
    """Gera o vetor de características de cada sinal.

    ``fit`` recebe apenas sinais normais de treino e define a banda
    espectral (quando relativa ao pico estimado).
    """

    def __init__(self, fs: float, config: ConfigCaracteristicas | None = None):
        if fs is None or fs <= 0:
            raise ValueError("fs deve vir do Delta_X dos arquivos.")
        self.fs = float(fs)
        self.config = config or ConfigCaracteristicas()

    def fit(self, X_normal: np.ndarray) -> "ExtratorCaracteristicas":
        c = self.config
        f, _ = espectro_hann(X_normal[0], self.fs, c.n_fft)
        mags = np.vstack([espectro_hann(x, self.fs, c.n_fft)[1] for x in X_normal])
        media = mags.mean(axis=0)
        media[0] = 0.0  # ignora componente DC
        self.f_pico_ = float(f[np.argmax(media)])
        if c.banda_hz is not None:
            lo, hi = c.banda_hz
        elif c.banda_relativa is not None:
            lo, hi = c.banda_relativa[0] * self.f_pico_, c.banda_relativa[1] * self.f_pico_
        else:
            lo, hi = 0.0, self.fs / 2
        hi = min(hi, self.fs / 2)
        self.banda_ = (float(lo), float(hi))
        self.mascara_ = (f >= lo) & (f <= hi)
        n_raias = int(self.mascara_.sum())
        if n_raias < 2:
            raise ValueError(f"Banda {self.banda_} Hz sem raias espectrais "
                             "suficientes; aumente n_fft ou a banda.")
        # com resolução grosseira, cada bin recebe ao menos uma raia
        self.n_bins_ = min(c.n_bins_espectro, n_raias)
        self.nomes_ = self._nomes()
        return self

    def _nomes(self) -> list[str]:
        c, nomes = self.config, []
        if c.usar_espectro:
            nomes += [f"fft_bin{i:02d}" for i in range(self.n_bins_)]
            nomes += ["fft_centroide_hz", "fft_largura_hz", "fft_pico_hz",
                      "fft_energia_banda"]
        if c.usar_envoltoria:
            nomes += NOMES_ENV
        if c.usar_eos:
            nomes += NOMES_EOS
        if c.usar_pacotes:
            nomes += [f"wp_e{i}" for i in range(2 ** c.nivel_pacotes)]
        return nomes

    def _um(self, x: np.ndarray) -> np.ndarray:
        c, blocos = self.config, []
        if c.usar_espectro:
            f, mag = espectro_hann(x, self.fs, c.n_fft)
            fb, mb = f[self.mascara_], mag[self.mascara_]
            p = mb / (mb.sum() + _EPS)
            centro = np.sum(fb * p)
            largura = np.sqrt(np.sum(p * (fb - centro) ** 2))
            blocos += [_resumir_banda(mb, self.n_bins_),
                       [centro, largura, fb[np.argmax(mb)], np.sum(mb ** 2)]]
        if c.usar_envoltoria:
            blocos.append(caracteristicas_envoltoria(x, self.fs))
        if c.usar_eos:
            blocos.append(estatisticas_ordem_superior(x))
        if c.usar_pacotes:
            blocos.append(energias_pacotes_wavelet(x, c.wavelet_pacotes,
                                                   c.nivel_pacotes))
        return np.concatenate([np.ravel(b) for b in blocos])

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mascara_"):
            raise RuntimeError("Extrator não ajustado: chame fit().")
        F = np.vstack([self._um(x) for x in np.atleast_2d(X)])
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, X_normal):
        return self.fit(X_normal).transform(X_normal)


class RedutorPCA:
    """Padronização + PCA ajustados só nos normais de treino.

    Saída: componentes retidos e, opcionalmente, o erro de reconstrução
    (resíduo no subespaço descartado), que costuma ser sensível a
    padrões ausentes do treino.
    """

    def __init__(self, variancia: float | int = 0.95, incluir_residuo: bool = True):
        self.variancia = variancia
        self.incluir_residuo = incluir_residuo

    def fit(self, F_normal: np.ndarray) -> "RedutorPCA":
        self.scaler_ = StandardScaler().fit(F_normal)
        Z = self.scaler_.transform(F_normal)
        n_max = min(Z.shape) - 1
        var = self.variancia
        if isinstance(var, int):
            var = min(var, n_max)
        self.pca_ = PCA(n_components=var, svd_solver="full").fit(Z)
        return self

    def transform(self, F: np.ndarray) -> np.ndarray:
        Z = self.scaler_.transform(F)
        T = self.pca_.transform(Z)
        if not self.incluir_residuo:
            return T
        Zr = self.pca_.inverse_transform(T)
        residuo = np.sqrt(np.sum((Z - Zr) ** 2, axis=1, keepdims=True))
        return np.hstack([T, residuo])

    def fit_transform(self, F_normal):
        return self.fit(F_normal).transform(F_normal)

    @property
    def n_componentes_(self) -> int:
        return int(self.pca_.n_components_)
