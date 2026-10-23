#!/usr/bin/env python3
"""Gera as figuras exploratórias do Capítulo 5 com os nomes usados na tese.

    python scripts/figuras_exploratorias.py \
        --exp1 dados/exp1 --exp2 dados/exp2 --saida figuras

Figuras (nomes exatos dos arquivos):
    01_sinais_tofd_individuais.png      07_fft_media_aerog.png
    02_fft_media_solda.png              08_sinal_envelope_fft_aerog.png
    03_sinal_envelope_fft_solda.png     09_boxplot_rms_aerog.png
    04_boxplot_rms_solda.png            10_media_std_aerog.png
    05_media_std_solda.png              11_comparacao_fft_datasets.png
    06_sinais_aerog_individuais.png     12_psd_todas_classes.png
    13_scatter_energia_pico_solda.png   14_scatter_energia_pico_aerog.png
    15_sinais_normalizados_comparacao.png
    16_histograma_amplitude_solda.png   17_histograma_amplitude_aerog.png

Só são geradas as figuras cujos dados foram informados (--exp1 e/ou --exp2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import welch  # noqa: E402

from ndt_novelty.features import envoltoria, espectro_hann  # noqa: E402
from ndt_novelty.io_labview import carregar_conjunto  # noqa: E402
from ndt_novelty.preprocessing import NormalizadorComponentWise  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
DPI = 200


def _carregar(pasta, config):
    cfg = json.loads((RAIZ / "configs" / config).read_text(encoding="utf-8"))
    return carregar_conjunto(pasta, cfg["classes"], cfg["classe_normal"],
                             cfg.get("n_amostras")), cfg["classes"]


def _t_us(d):
    return np.arange(d.X.shape[1]) / d.fs * 1e6


def _salvar(fig, saida, nome):
    fig.tight_layout()
    fig.savefig(saida / nome, dpi=DPI)
    plt.close(fig)
    print("  ", nome)


def sinais_individuais(d, classes, saida, nome, idx=0):
    t = _t_us(d)
    fig, axs = plt.subplots(len(classes), 1, figsize=(7, 1.6 * len(classes)), sharex=True)
    for ax, c in zip(np.atleast_1d(axs), classes):
        x = d.X[d.y == c][idx]
        ax.plot(t, x, lw=0.7)
        ax.set_ylabel(c, rotation=0, ha="right", va="center")
    np.atleast_1d(axs)[-1].set_xlabel("Tempo (µs)")
    _salvar(fig, saida, nome)


def fft_media(d, classes, saida, nome, fmax_mhz):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in classes:
        mags = [espectro_hann(x, d.fs)[1] for x in d.X[d.y == c]]
        f = espectro_hann(d.X[0], d.fs)[0] / 1e6
        ax.plot(f, np.mean(mags, axis=0), lw=1, label=c)
    ax.set(xlim=(0, fmax_mhz), xlabel="Frequência (MHz)", ylabel="|X(f)| médio")
    ax.legend(fontsize=8)
    _salvar(fig, saida, nome)


def sinal_envelope_fft(d, classes, saida, nome, fmax_mhz):
    t = _t_us(d)
    normal, defeito = classes[0], classes[1]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    for lin, c in enumerate((normal, defeito)):
        x = d.X[d.y == c][0]
        axs[lin, 0].plot(t, x, lw=0.6, label="sinal")
        axs[lin, 0].plot(t, envoltoria(x), "r", lw=1, label="envoltória (Hilbert)")
        axs[lin, 0].set(title=c, xlabel="Tempo (µs)")
        axs[lin, 0].legend(fontsize=7)
        f, m = espectro_hann(x, d.fs)
        axs[lin, 1].plot(f / 1e6, m, lw=0.8)
        axs[lin, 1].set(xlim=(0, fmax_mhz), title=f"{c} — espectro", xlabel="Frequência (MHz)")
    _salvar(fig, saida, nome)


def boxplot_rms(d, classes, saida, nome):
    rms = [np.sqrt(np.mean(d.X[d.y == c] ** 2, axis=1)) for c in classes]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(rms)
    ax.set_xticks(range(1, len(classes) + 1), classes)
    ax.set(ylabel="RMS")
    _salvar(fig, saida, nome)


def media_std(d, classes, saida, nome):
    t = _t_us(d)
    fig, axs = plt.subplots(len(classes), 1, figsize=(7, 1.6 * len(classes)), sharex=True)
    for ax, c in zip(np.atleast_1d(axs), classes):
        X = d.X[d.y == c]
        mu, sd = X.mean(axis=0), X.std(axis=0)
        ax.plot(t, mu, lw=0.7)
        ax.fill_between(t, mu - sd, mu + sd, alpha=0.3)
        ax.set_ylabel(c, rotation=0, ha="right", va="center")
    np.atleast_1d(axs)[-1].set_xlabel("Tempo (µs)")
    _salvar(fig, saida, nome)


def scatter_energia_pico(d, classes, saida, nome):
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in classes:
        X = d.X[d.y == c]
        ax.scatter(np.sum(X ** 2, axis=1), np.max(np.abs(X), axis=1), s=12, label=c, alpha=0.7)
    ax.set(xlabel="Energia", ylabel="Amplitude de pico")
    ax.legend(fontsize=8)
    _salvar(fig, saida, nome)


def histograma(d, classes, saida, nome):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in classes:
        ax.hist(d.X[d.y == c].ravel(), bins=150, histtype="step", density=True, label=c)
    ax.set(xlabel="Amplitude", ylabel="Densidade", yscale="log")
    ax.legend(fontsize=8)
    _salvar(fig, saida, nome)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1")
    ap.add_argument("--exp2")
    ap.add_argument("--saida", default="figuras")
    a = ap.parse_args(argv)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)

    d1 = d2 = None
    if a.exp1:
        d1, c1 = _carregar(a.exp1, "exp1_tofd_solda.json")
        sinais_individuais(d1, c1, saida, "01_sinais_tofd_individuais.png")
        fft_media(d1, c1, saida, "02_fft_media_solda.png", 15)
        sinal_envelope_fft(d1, c1, saida, "03_sinal_envelope_fft_solda.png", 15)
        boxplot_rms(d1, c1, saida, "04_boxplot_rms_solda.png")
        media_std(d1, c1, saida, "05_media_std_solda.png")
        scatter_energia_pico(d1, c1, saida, "13_scatter_energia_pico_solda.png")
        histograma(d1, c1, saida, "16_histograma_amplitude_solda.png")
    if a.exp2:
        d2, c2 = _carregar(a.exp2, "exp2_imersao_aerogerador.json")
        sinais_individuais(d2, c2, saida, "06_sinais_aerog_individuais.png")
        fft_media(d2, c2, saida, "07_fft_media_aerog.png", 3)
        sinal_envelope_fft(d2, c2, saida, "08_sinal_envelope_fft_aerog.png", 3)
        boxplot_rms(d2, c2, saida, "09_boxplot_rms_aerog.png")
        media_std(d2, c2, saida, "10_media_std_aerog.png")
        scatter_energia_pico(d2, c2, saida, "14_scatter_energia_pico_aerog.png")
        histograma(d2, c2, saida, "17_histograma_amplitude_aerog.png")

    if d1 is not None and d2 is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        for d, rot in ((d1, "Exp. 1 — TOFD (solda)"), (d2, "Exp. 2 — imersão (aerogerador)")):
            mags = np.mean([espectro_hann(x, d.fs)[1] for x in d.X[d.novidade == 0]], axis=0)
            f = espectro_hann(d.X[0], d.fs)[0] / 1e6
            ax.plot(f, mags / mags.max(), label=rot)
        ax.set(xlim=(0, 15), xlabel="Frequência (MHz)", ylabel="|X(f)| normalizado")
        ax.legend()
        _salvar(fig, saida, "11_comparacao_fft_datasets.png")

        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, (d, c, tit, fmax) in zip(axs, ((d1, c1, "Exp. 1", 15), (d2, c2, "Exp. 2", 3))):
            for cl in c:
                f, P = welch(d.X[d.y == cl], fs=d.fs, nperseg=512, axis=1)
                ax.semilogy(f / 1e6, P.mean(axis=0), lw=1, label=cl)
            ax.set(xlim=(0, fmax), title=tit, xlabel="Frequência (MHz)", ylabel="DEP")
            ax.legend(fontsize=7)
        _salvar(fig, saida, "12_psd_todas_classes.png")

        fig, axs = plt.subplots(2, 1, figsize=(8, 6))
        for ax, (d, tit) in zip(axs, ((d1, "Exp. 1"), (d2, "Exp. 2"))):
            N = NormalizadorComponentWise().fit_transform(d.X[d.novidade == 0])
            ax.plot(_t_us(d), N[:5].T, lw=0.5)
            ax.set(title=f"{tit} — sinais normais após normalização component-wise",
                   xlabel="Tempo (µs)")
        _salvar(fig, saida, "15_sinais_normalizados_comparacao.png")


if __name__ == "__main__":
    main()
