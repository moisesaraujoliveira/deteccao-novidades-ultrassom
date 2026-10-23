import numpy as np
import pytest

from ndt_novelty import ConfigCadeia, carregar_conjunto, criar_detector, validacao_cruzada
from ndt_novelty.evaluation import (jaccard, metricas_binarias, metricas_por_regiao,
                                    regioes_temporais, tabela_wilcoxon)
from ndt_novelty.sintetico import gerar_pastas
from ndt_novelty.temporal import janelas



def test_jaccard():
    assert jaccard([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(1 / 3)
    assert jaccard([0, 0], [0, 0]) == 1.0


def test_metricas():
    m = metricas_binarias([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.7, 0.9])
    assert m["acuracia"] == 0.75 and m["tpr"] == 1.0 and m["fpr"] == 0.5
    assert m["auc"] == 1.0


def test_regioes():
    reg = regioes_temporais([0, 0, 0, 1, 1, 1, 0, 0], margem=1)
    assert list(reg) == ["normal", "normal", "transicao", "transicao",
                         "defeito", "transicao", "transicao", "normal"]
    r = metricas_por_regiao([0, 0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0, 0], 1)
    assert r["defeito"]["acuracia"] == 1.0


def test_janelas_causais():
    P = np.arange(6.0).reshape(3, 2)
    X, Y = janelas(P, 2)
    assert X.shape == (3, 2, 2)
    np.testing.assert_array_equal(X[2], P[:2])
    np.testing.assert_array_equal(Y, P)


@pytest.mark.parametrize("validador", [None, "media_movel", "lstm"])
def test_ensemble(validador, nuvens):
    if validador == "lstm":
        pytest.importorskip("torch")
    normal, tn, nov = nuvens
    ens = criar_detector("Ensemble", {"validador": validador,
                                      "parametros_validador": {"janela": 4, "epocas": 50}})
    ens.fit(normal, posicoes=np.arange(len(normal)))
    seq = np.r_[tn[:40], nov[:20], tn[40:80]]
    verdade = np.r_[np.zeros(40), np.ones(20), np.zeros(40)]
    pred = ens.predict(seq, posicoes=np.arange(len(seq)))
    assert np.mean(pred == verdade) > 0.85


def test_validacao_cruzada_ponta_a_ponta(tmp_path):
    raiz = gerar_pastas(tmp_path / "exp1", "exp1", n_por_classe=20)
    d = carregar_conjunto(raiz, ["SD", "FF", "FPTC", "IC", "PO"], "SD")
    cfg = ConfigCadeia.de_dict({"caracteristicas": {"banda_hz": [2e6, 8e6]}})
    fab = {m: (lambda m=m: criar_detector(m, {"n_init": 5} if m == "K-means" else None))
           for m in ["K-means", "VNN"]}
    res = validacao_cruzada(d, fab, cfg, n_folds=4, verbose=False)
    r = res.resumo()
    assert set(r) == {"K-means", "VNN"}
    assert r["VNN"]["auc_global"] > 0.9
    assert not np.any(np.isnan(res.escores["VNN"]))
    assert len(tabela_wilcoxon(res)) == 1
    # cada fold treinou só com normais
    assert all(f["n_treino_normal"] <= 20 for f in res.info_folds)
