"""Gerador de A-scans sintéticos para testes e demonstração.

NÃO reproduz os dados experimentais da tese. Serve apenas para verificar
que a cadeia funciona de ponta a ponta sem acesso aos arquivos originais.

Modelo: pulsos gaussianos modulados (frequência central fc) somados a ruído.

* TOFD (Exp. 1): onda lateral + eco de fundo; defeitos acrescentam ecos
  difratados entre ambos (FF, FPTC, IC) ou múltiplos ecos fracos (PO).
* Imersão (Exp. 2): eco de superfície seguido de reverberações que decaem;
  defeitos alteram o decaimento e inserem ecos intermediários.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .io_labview import salvar_labview_txt


def pulso(t, t0, fc, largura, amp=1.0, fase=0.0):
    return amp * np.exp(-((t - t0) / largura) ** 2) * np.cos(2 * np.pi * fc * (t - t0) + fase)


def ascan_tofd(classe: str, rng, n=2500, fs=500e6, fc=5e6, ruido=0.03):
    t = np.arange(n) / fs
    larg = 1.2 / fc
    jit = rng.normal(0, 2e-9)
    x = pulso(t, 0.6e-6 + jit, fc, larg, 0.5)                   # onda lateral
    x += pulso(t, 4.0e-6 + jit, fc, larg, 1.0, np.pi)           # eco de fundo
    if classe in {"FF", "FPTC", "IC"}:
        prof = {"FF": 2.0e-6, "FPTC": 3.4e-6, "IC": 2.6e-6}[classe]
        prof += rng.normal(0, 0.1e-6)
        x += pulso(t, prof, fc, larg, rng.uniform(0.25, 0.45))
        x += pulso(t, prof + 0.25e-6, fc, larg, rng.uniform(0.15, 0.3), np.pi)
        if classe == "FPTC":
            x *= np.where(t > 3.6e-6, 0.6, 1.0)                 # sombra no fundo
    elif classe == "PO":
        for _ in range(rng.integers(3, 7)):
            x += pulso(t, rng.uniform(1.2e-6, 3.5e-6), fc * 1.2, larg * 0.7,
                       rng.uniform(0.08, 0.18))
    return x + rng.normal(0, ruido, n)


def ascan_imersao(classe: str, rng, n=2500, fs=100e6, fc=1e6, ruido=0.03):
    t = np.arange(n) / fs
    larg = 1.0 / fc
    x = np.zeros(n)
    tau = 6e-6 if classe == "SEM_DEFEITO" else {"DEFEITO1": 4.5e-6,
                                                 "DEFEITO2": 3.5e-6,
                                                 "DEFEITO3": 5.0e-6}[classe]
    for i in range(6):
        ti = 2e-6 + i * 3e-6 + rng.normal(0, 2e-8)
        x += pulso(t, ti, fc, larg, np.exp(-(ti - 2e-6) / tau) * (1 if i == 0 else 0.6))
    if classe != "SEM_DEFEITO":
        x += pulso(t, rng.uniform(6e-6, 12e-6), fc * 0.8, larg, rng.uniform(0.15, 0.3))
    return x + rng.normal(0, ruido, n)


EXPERIMENTOS = {
    "exp1": {"classes": ["SD", "FF", "FPTC", "IC", "PO"], "normal": "SD",
             "gerador": ascan_tofd, "fs": 500e6, "n": 120},
    "exp2": {"classes": ["SEM_DEFEITO", "DEFEITO1", "DEFEITO2", "DEFEITO3"],
             "normal": "SEM_DEFEITO", "gerador": ascan_imersao, "fs": 100e6, "n": 100},
}


def gerar_arrays(experimento="exp1", n_por_classe=None, n_amostras=2500, semente=0):
    cfg = EXPERIMENTOS[experimento]
    rng = np.random.default_rng(semente)
    n = n_por_classe or cfg["n"]
    X, y = [], []
    for c in cfg["classes"]:
        for _ in range(n):
            X.append(cfg["gerador"](c, rng, n=n_amostras, fs=cfg["fs"]))
            y.append(c)
    return np.array(X), np.array(y), cfg["fs"]


def gerar_pastas(destino, experimento="exp1", n_por_classe=None,
                 n_amostras=2500, semente=0) -> Path:
    """Grava a estrutura ``destino/<classe>/sinal_###.txt`` com Delta_X."""
    destino = Path(destino)
    X, y, fs = gerar_arrays(experimento, n_por_classe, n_amostras, semente)
    contagem: dict[str, int] = {}
    for x, c in zip(X, y):
        i = contagem.get(c, 0)
        salvar_labview_txt(destino / c / f"sinal_{i:03d}.txt", x, fs)
        contagem[c] = i + 1
    return destino
