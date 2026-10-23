import numpy as np

from ndt_novelty.features import (ConfigCaracteristicas, ExtratorCaracteristicas,
                                  RedutorPCA, energias_pacotes_wavelet, envoltoria,
                                  estatisticas_ordem_superior)
from ndt_novelty.preprocessing import NormalizadorComponentWise, denoise_dwt
from ndt_novelty.sintetico import gerar_arrays


def test_normalizador_usa_so_treino():
    rng = np.random.default_rng(0)
    tr = rng.normal(2, 3, (50, 10))
    n = NormalizadorComponentWise().fit(tr)
    z = n.transform(tr)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-12)
    # transformar outro conjunto não altera os parâmetros
    n.transform(rng.normal(10, 1, (5, 10)))
    np.testing.assert_allclose(n.media_, tr.mean(0))


def test_dwt_reduz_ruido():
    t = np.arange(2048) / 500e6
    limpo = np.exp(-((t - 2e-6) / 2e-7) ** 2) * np.cos(2 * np.pi * 5e6 * t)
    ruidoso = limpo + np.random.default_rng(0).normal(0, 0.1, t.size)
    filtrado = denoise_dwt(ruidoso)
    assert filtrado.shape == ruidoso.shape
    assert np.mean((filtrado - limpo) ** 2) < np.mean((ruidoso - limpo) ** 2)


def test_envoltoria_de_tom_puro_e_constante():
    x = np.cos(2 * np.pi * 0.05 * np.arange(1000))
    e = envoltoria(x)[100:-100]
    np.testing.assert_allclose(e, 1.0, atol=0.02)


def test_eos_e_pacotes():
    x = np.random.default_rng(0).normal(size=4096)
    eos = estatisticas_ordem_superior(x)
    assert eos[4] == np.float64(eos[4]) and 2.5 < eos[4] < 3.5   # curtose gaussiana ~3
    e = energias_pacotes_wavelet(x)
    assert e.shape == (8,) and np.isclose(e.sum(), 1.0)


def test_extrator_e_pca():
    X, y, fs = gerar_arrays("exp1", n_por_classe=15)
    normais = X[y == "SD"]
    ext = ExtratorCaracteristicas(fs, ConfigCaracteristicas(banda_hz=(2e6, 8e6)))
    F = ext.fit_transform(normais)
    assert F.shape[1] == len(ext.nomes_)
    assert np.all(np.isfinite(F))
    assert 4e6 < ext.f_pico_ < 6e6
    pca = RedutorPCA(0.95).fit(F)
    Z = pca.transform(ext.transform(X))
    assert Z.shape == (len(X), pca.n_componentes_ + 1)
