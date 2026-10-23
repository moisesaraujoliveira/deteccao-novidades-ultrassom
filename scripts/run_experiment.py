#!/usr/bin/env python3
"""Executa o protocolo completo de avaliação de um experimento.

Exemplo:
    python scripts/run_experiment.py \
        --dados dados/exp1 --config configs/exp1_tofd_solda.json \
        --saida resultados/exp1

Saídas em --saida:
    metricas_por_fold.csv   métricas de cada método em cada fold
    resumo.json             média e desvio por método + AUC global
    wilcoxon.csv            teste de Wilcoxon pareado entre métodos
    acuracia_por_classe.json
    info_folds.json         componentes PCA, banda e pico espectral por fold
    escores_oof.csv         escores fora-do-fold (para refazer ROC/limiares)
    roc.png, acuracia_folds.png, vnn_curva_k.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ndt_novelty import (CadeiaProcessamento, ConfigCadeia, carregar_conjunto,  # noqa: E402
                         criar_detector, tabela_wilcoxon, validacao_cruzada)
from ndt_novelty.evaluation import acuracia_por_classe  # noqa: E402


def _json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", required=True, help="pasta com subpastas por classe")
    ap.add_argument("--config", required=True, help="arquivo JSON do experimento")
    ap.add_argument("--saida", required=True, help="pasta de resultados")
    ap.add_argument("--metodos", nargs="*", default=None,
                    help="subconjunto de métodos (padrão: todos da config)")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--semente", type=int, default=None)
    ap.add_argument("--sem-figuras", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    val = cfg.get("validacao", {})
    n_folds = args.folds or val.get("n_folds", 10)
    semente = val.get("semente", 0) if args.semente is None else args.semente
    percentil = val.get("percentil_limiar", 95.0)
    cv_ref = val.get("cv_referencia", 0)

    dados = carregar_conjunto(args.dados, cfg["classes"], cfg["classe_normal"],
                              n_amostras=cfg.get("n_amostras"))
    print(f"{cfg.get('nome', '')}\n  {len(dados)} sinais x {dados.X.shape[1]} "
          f"amostras | fs = {dados.fs / 1e6:.1f} MS/s (lido do Delta_X)")
    for c in cfg["classes"]:
        print(f"  {c:>12s}: {np.sum(dados.y == c)} sinais")

    config_cadeia = ConfigCadeia.de_dict(cfg.get("cadeia", {}))
    metodos = cfg["metodos"]
    nomes = args.metodos or list(metodos)
    fabricas = {m: (lambda m=m: criar_detector(m, metodos.get(m), percentil, cv_ref))
                for m in nomes}

    res = validacao_cruzada(dados, fabricas, config_cadeia, n_folds, semente)

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    res.salvar_csv(saida / "metricas_por_fold.csv")
    resumo = res.resumo()
    (saida / "resumo.json").write_text(json.dumps(resumo, indent=2, default=_json),
                                       encoding="utf-8")
    wil = tabela_wilcoxon(res)
    with (saida / "wilcoxon.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(wil[0].keys()) if wil else ["vazio"])
        w.writeheader()
        w.writerows(wil)
    (saida / "acuracia_por_classe.json").write_text(
        json.dumps(acuracia_por_classe(res, dados), indent=2), encoding="utf-8")
    (saida / "info_folds.json").write_text(
        json.dumps(res.info_folds, indent=2, default=_json), encoding="utf-8")
    with (saida / "escores_oof.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arquivo", "classe", "posicao", "novidade"] + nomes)
        for i in range(len(dados)):
            w.writerow([dados.arquivos[i].name, dados.y[i], dados.posicao[i],
                        dados.novidade[i]] + [f"{res.escores[m][i]:.6g}" for m in nomes])

    print("\nResumo (média ± desvio nos folds):")
    print(f"{'método':>10s} {'acurácia':>15s} {'TPR':>15s} {'FPR':>15s} "
          f"{'AUC global':>11s} {'Jaccard':>15s}")
    for m, r in resumo.items():
        f = lambda k: f"{r[k]['media']:.3f}±{r[k]['desvio']:.3f}"  # noqa: E731
        print(f"{m:>10s} {f('acuracia'):>15s} {f('tpr'):>15s} {f('fpr'):>15s} "
              f"{r['auc_global']:>11.3f} {f('jaccard'):>15s}")

    if not args.sem_figuras:
        _figuras(res, dados, config_cadeia, metodos, saida, nomes)
    print(f"\nResultados gravados em {saida.resolve()}")


def _figuras(res, dados, config_cadeia, metodos, saida, nomes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for m in nomes:
        fpr, tpr, _ = res.curva_roc(m)
        ax.plot(fpr, tpr, label=f"{m} (AUC = {res.resumo()[m]['auc_global']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="Taxa de falso alarme", ylabel="Taxa de detecção",
           title="Curvas ROC (escores fora-do-fold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(saida / "roc.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([res.serie(m, "acuracia") for m in nomes])
    ax.set_xticks(range(1, len(nomes) + 1), nomes)
    ax.set(ylabel="Acurácia por fold", title="Distribuição da acurácia nos folds")
    fig.tight_layout()
    fig.savefig(saida / "acuracia_folds.png", dpi=200)
    plt.close(fig)

    if "VNN" in nomes:
        normais = dados.X[dados.novidade == 0]
        Z = CadeiaProcessamento(dados.fs, config_cadeia).fit_transform(normais)
        vnn = criar_detector("VNN", metodos.get("VNN")).fit(Z)
        k, media, desvio = vnn.curva_k()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(k, media, "o-", ms=3, label="média de $s_k$ (normais)")
        ax.fill_between(k, media - desvio, media + desvio, alpha=0.2)
        ax.axvline(vnn.k_estrela_, color="r", ls="--", label=f"$k^*$ = {vnn.k_estrela_}")
        ax.set(xlabel="k", ylabel="$s_k$", title="Seleção de $k^*$ no VNN")
        ax.legend()
        fig.tight_layout()
        fig.savefig(saida / "vnn_curva_k.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
