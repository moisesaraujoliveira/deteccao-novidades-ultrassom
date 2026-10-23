import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM

from ndt_novelty.detectors import (DetectorFuzzy, DetectorKMeans, DetectorLOF,
                                   DetectorSVDD, DetectorVNN, calibrar_ecdf)
from ndt_novelty.detectors.fuzzy import defuzzificar, pertinencias
from ndt_novelty.detectors.vnn import primeiro_estavel

DETECTORES = [
    lambda: DetectorKMeans(n_init=5),
    lambda: DetectorSVDD(),
    lambda: DetectorVNN(),
    lambda: DetectorVNN(modo="local"),
    lambda: DetectorVNN(modo="dispersao"),
    lambda: DetectorLOF(),
    lambda: DetectorFuzzy([DetectorKMeans(n_init=5), DetectorSVDD(), DetectorVNN()]),
]


@pytest.mark.parametrize("fabrica", DETECTORES)
def test_separa_novidades(fabrica, nuvens):
    normal, tn, nov = nuvens
    d = fabrica().fit(normal)
    s = np.r_[d.score_samples(tn), d.score_samples(nov)]
    y = np.r_[np.zeros(len(tn)), np.ones(len(nov))]
    assert roc_auc_score(y, s) > 0.95
    assert d.predict(nov).mean() > 0.9
    # FAR em normais de teste próxima da nominal (5 %)
    assert d.predict(tn).mean() < 0.2


def test_limiar_percentil_95(nuvens):
    normal, _, _ = nuvens
    d = DetectorVNN().fit(normal)
    assert np.mean(d.escores_treino_ > d.limiar_) == pytest.approx(0.05, abs=0.01)


def test_cv_referencia(nuvens):
    normal, tn, _ = nuvens
    d = DetectorKMeans(n_init=5, cv_referencia=5).fit(normal)
    assert d.escores_treino_.shape == (len(normal),)
    assert d.predict(tn).mean() < 0.2


def test_svdd_equivale_ocsvm(nuvens):
    normal, tn, nov = nuvens
    d = DetectorSVDD().fit(normal)
    oc = OneClassSVM(kernel="rbf", gamma=d.gamma_, nu=d.nu_, tol=1e-6).fit(normal)
    X = np.r_[tn, nov]
    # mesma ordenação (escore SVDD é função decrescente da decisão da OCSVM)
    r = np.corrcoef(np.argsort(np.argsort(d.score_samples(X))),
                    np.argsort(np.argsort(-oc.decision_function(X))))[0, 1]
    assert r > 0.999


def test_primeiro_estavel():
    curva = np.array([1.0, 1.5, 1.7, 1.72, 1.73, 1.735])
    assert primeiro_estavel(curva, 0.02, 1) == 3
    assert primeiro_estavel(curva, 1e-6, 1) == len(curva)


def test_vnn_k_estrela_cresce_com_delta_menor(nuvens):
    normal, _, _ = nuvens
    k_largo = DetectorVNN(delta=0.05).fit(normal).k_estrela_
    k_fino = DetectorVNN(delta=0.01).fit(normal).k_estrela_
    assert k_fino >= k_largo >= 2


def test_vnn_exclui_proprio_ponto():
    X = np.array([[0.0], [1.0], [3.0], [6.0]])
    d = DetectorVNN(k_min=1, k_max=1, delta=0.5).fit(X)
    np.testing.assert_allclose(d.escores_treino_, [1, 1, 2, 3])


def test_calibracao_monotona_e_limitada():
    ref = np.arange(100.0)
    v = np.array([-5, 0, 50, 99, 100, 150, 1e6])
    p = calibrar_ecdf(ref, v)
    assert np.all(np.diff(p) >= 0) and p.min() >= 0 and p.max() <= 1
    assert p[-1] > p[-2] > p[-3]    # cauda preserva ordenação acima do máximo


def test_fuzzy_conjuntos():
    mu = pertinencias(np.array([0.0, 0.5, 1.0]))
    assert mu.shape == (3, 5)
    np.testing.assert_allclose(defuzzificar(mu), [0.0, 0.5, 1.0])
    p = np.linspace(0, 1, 11)
    np.testing.assert_allclose(defuzzificar(pertinencias(p)), p, atol=1e-12)
