"""Protocolo de avaliação.

* Validação cruzada estratificada (k = 10). Em cada fold, a cadeia de
  processamento e os detectores são reajustados usando APENAS as amostras
  normais das partições de treino; as amostras defeituosas dessas partições
  são descartadas (nunca vistas). O fold de teste contém todas as classes.
* Limiar: percentil 95 dos escores normais de treino (FAR nominal de 5 %).
* Métricas: acurácia, taxa de detecção (TPR), taxa de falso alarme (FPR),
  precisão, F1, acurácia balanceada, AUC e índice de Jaccard.
* Comparação entre métodos: teste de Wilcoxon pareado sobre os folds.
"""
from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from .ensemble import EnsembleNovidade
from .io_labview import ConjuntoUS
from .pipeline import CadeiaProcessamento, ConfigCadeia


# ------------------------------------------------------------- métricas
def jaccard(pred: np.ndarray, verdade: np.ndarray) -> float:
    """J = |A ∩ B| / |A ∪ B|, A = posições sinalizadas, B = posições com defeito."""
    a, b = np.asarray(pred, bool), np.asarray(verdade, bool)
    uniao = np.sum(a | b)
    return float(np.sum(a & b) / uniao) if uniao else 1.0


def metricas_binarias(y_true, y_pred, escores=None) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    vp = np.sum((y_true == 1) & (y_pred == 1))
    vn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tpr = vp / (vp + fn) if vp + fn else np.nan
    fpr = fp / (fp + vn) if fp + vn else np.nan
    prec = vp / (vp + fp) if vp + fp else np.nan
    if np.isnan(prec) or np.isnan(tpr) or prec + tpr == 0:
        f1 = np.nan
    else:
        f1 = 2 * prec * tpr / (prec + tpr)
    m = {
        "acuracia": (vp + vn) / len(y_true),
        "tpr": tpr, "fpr": fpr, "precisao": prec, "f1": f1,
        "acuracia_balanceada": np.nanmean([tpr, 1 - fpr]),
        "jaccard": jaccard(y_pred, y_true),
        "vp": int(vp), "vn": int(vn), "fp": int(fp), "fn": int(fn),
    }
    if escores is not None and len(np.unique(y_true)) == 2:
        m["auc"] = float(roc_auc_score(y_true, escores))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in m.items()}


def regioes_temporais(verdade_seq: np.ndarray, margem: int = 2) -> np.ndarray:
    """Rotula cada posição como 'normal', 'transicao' ou 'defeito'.

    Transição = até ``margem`` posições de distância de uma mudança de
    estado verdadeiro ao longo da varredura.
    """
    v = np.asarray(verdade_seq, int)
    reg = np.where(v == 1, "defeito", "normal").astype(object)
    mudancas = np.flatnonzero(np.diff(v) != 0)
    for m in mudancas:
        reg[max(0, m - margem + 1): m + margem + 1] = "transicao"
    return reg


def metricas_por_regiao(verdade_seq, pred_seq, margem: int = 2) -> dict:
    reg = regioes_temporais(verdade_seq, margem)
    v, p = np.asarray(verdade_seq), np.asarray(pred_seq)
    return {r: {"n": int(np.sum(reg == r)),
                "acuracia": float(np.mean(v[reg == r] == p[reg == r]))}
            for r in ("normal", "transicao", "defeito") if np.any(reg == r)}


# --------------------------------------------------- validação cruzada
@dataclass
class ResultadoCV:
    por_fold: list[dict] = field(default_factory=list)
    # escores fora-do-fold concatenados, por método
    escores: dict[str, np.ndarray] = field(default_factory=dict)
    predicoes: dict[str, np.ndarray] = field(default_factory=dict)
    verdade: np.ndarray | None = None
    info_folds: list[dict] = field(default_factory=list)

    def metodos(self) -> list[str]:
        return list(dict.fromkeys(r["metodo"] for r in self.por_fold))

    def serie(self, metodo: str, metrica: str) -> np.ndarray:
        return np.array([r[metrica] for r in self.por_fold if r["metodo"] == metodo])

    def resumo(self, metricas=("acuracia", "tpr", "fpr", "f1", "auc", "jaccard")):
        out = {}
        for m in self.metodos():
            out[m] = {}
            for k in metricas:
                s = self.serie(m, k)
                out[m][k] = {"media": float(np.nanmean(s)), "desvio": float(np.nanstd(s))}
            out[m]["auc_global"] = float(roc_auc_score(self.verdade, self.escores[m]))
        return out

    def salvar_csv(self, caminho: str | Path):
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        chaves = list(self.por_fold[0].keys())
        with caminho.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=chaves)
            w.writeheader()
            w.writerows(self.por_fold)

    def curva_roc(self, metodo: str):
        return roc_curve(self.verdade, self.escores[metodo])


def validacao_cruzada(dados: ConjuntoUS,
                      fabricas: dict[str, Callable[[], object]],
                      config_cadeia: ConfigCadeia | None = None,
                      n_folds: int = 10, semente: int = 0,
                      verbose: bool = True) -> ResultadoCV:
    """Executa a validação cruzada estratificada para vários métodos.

    ``fabricas`` mapeia nome -> função sem argumentos que devolve um detector
    NOVO (evita vazamento de estado entre folds).
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semente)
    n = len(dados)
    res = ResultadoCV(verdade=dados.novidade.copy())
    for nome in fabricas:
        res.escores[nome] = np.full(n, np.nan)
        res.predicoes[nome] = np.zeros(n, dtype=int)

    grupos = np.unique(dados.y, return_inverse=True)[1]  # varredura de origem

    for f, (tr, te) in enumerate(skf.split(dados.X, dados.y)):
        tr_norm = tr[dados.novidade[tr] == 0]
        cadeia = CadeiaProcessamento(dados.fs, config_cadeia).fit(dados.X[tr_norm])
        Z_tr, Z_te = cadeia.transform(dados.X[tr_norm]), cadeia.transform(dados.X[te])
        res.info_folds.append({"fold": f, "n_treino_normal": len(tr_norm),
                               "n_teste": len(te),
                               "n_componentes_pca": cadeia.pca_.n_componentes_,
                               "f_pico_hz": cadeia.extrator_.f_pico_,
                               "banda_hz": cadeia.extrator_.banda_})

        for nome, fabrica in fabricas.items():
            det = fabrica()
            if isinstance(det, EnsembleNovidade):
                det.fit(Z_tr, posicoes=dados.posicao[tr_norm], grupos=grupos[tr_norm])
                s = det.score_samples(Z_te, posicoes=dados.posicao[te], grupos=grupos[te])
            else:
                det.fit(Z_tr)
                s = det.score_samples(Z_te)
            pred = (s > det.limiar_).astype(int)
            res.escores[nome][te], res.predicoes[nome][te] = s, pred
            linha = {"fold": f, "metodo": nome}
            linha.update(metricas_binarias(dados.novidade[te], pred, s))
            if hasattr(det, "k_estrela_"):
                linha["k_estrela"] = det.k_estrela_
            elif hasattr(det, "k_"):
                linha["k_estrela"] = det.k_
            else:
                linha["k_estrela"] = ""
            res.por_fold.append(linha)
        if verbose:
            txt = "  ".join(f"{r['metodo']}={r['acuracia']:.3f}"
                            for r in res.por_fold if r["fold"] == f)
            print(f"[fold {f + 1:02d}/{n_folds}] {txt}", flush=True)
    return res


def tabela_wilcoxon(res: ResultadoCV, metrica: str = "acuracia",
                    alfa: float = 0.05) -> list[dict]:
    """Teste de Wilcoxon pareado (bilateral) entre todos os pares de métodos."""
    saida = []
    for a, b in itertools.combinations(res.metodos(), 2):
        xa, xb = res.serie(a, metrica), res.serie(b, metrica)
        if np.allclose(xa, xb):
            p = 1.0
        else:
            p = float(wilcoxon(xa, xb, zero_method="zsplit").pvalue)
        saida.append({"metodo_a": a, "metodo_b": b,
                      "media_a": float(np.mean(xa)), "media_b": float(np.mean(xb)),
                      "p_valor": p, "significativo": p < alfa})
    return saida


def acuracia_por_classe(res: ResultadoCV, dados: ConjuntoUS,
                        metodos: Sequence[str] | None = None) -> dict:
    """Fração de amostras corretamente tratadas em cada classe."""
    metodos = metodos or res.metodos()
    out = {}
    for m in metodos:
        out[m] = {}
        for c in np.unique(dados.y):
            idx = dados.y == c
            out[m][str(c)] = float(np.mean(res.predicoes[m][idx] == dados.novidade[idx]))
    return out
