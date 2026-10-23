#!/usr/bin/env python3
"""Demonstração mínima da API, sem arquivos: dados sintéticos em memória.

    python examples/demo_sintetico.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ndt_novelty import CadeiaProcessamento, ConfigCadeia, criar_detector  # noqa: E402
from ndt_novelty.evaluation import metricas_binarias  # noqa: E402
from ndt_novelty.sintetico import gerar_arrays  # noqa: E402

X, y, fs = gerar_arrays("exp1", n_por_classe=60, semente=42)
normal = y == "SD"
rng = np.random.default_rng(0)
idx_normais = np.flatnonzero(normal)
rng.shuffle(idx_normais)
treino = idx_normais[:45]                       # só sinais normais no treino
teste = np.setdiff1d(np.arange(len(y)), treino)

# 1) cadeia de processamento ajustada apenas com normais de treino
config = ConfigCadeia.de_dict({"caracteristicas": {"banda_hz": [2e6, 8e6]}})
cadeia = CadeiaProcessamento(fs, config).fit(X[treino])
Z_tr, Z_te = cadeia.transform(X[treino]), cadeia.transform(X[teste])
print(f"fs = {fs/1e6:.0f} MS/s | pico espectral estimado = {cadeia.extrator_.f_pico_/1e6:.2f} MHz"
      f" | componentes PCA = {cadeia.pca_.n_componentes_}")

# 2) detectores
verdade = (~normal[teste]).astype(int)
for nome in ["K-means", "SVDD", "VNN", "Fuzzy"]:
    det = criar_detector(nome).fit(Z_tr)
    s = det.score_samples(Z_te)
    m = metricas_binarias(verdade, (s > det.limiar_).astype(int), s)
    extra = f" | k* = {det.k_estrela_}" if nome == "VNN" else ""
    print(f"{nome:>8s}: acurácia={m['acuracia']:.3f} TPR={m['tpr']:.3f} "
          f"FPR={m['fpr']:.3f} AUC={m['auc']:.3f}{extra}")

# 3) ensemble com validação temporal (requer posição de varredura)
pos = np.tile(np.arange(60), 5)                      # posição dentro de cada classe
grp = np.unique(y, return_inverse=True)[1]               # varredura de origem
try:
    import torch  # noqa: F401
    validador = "lstm"
except ImportError:
    validador = "media_movel"
ens = criar_detector("Ensemble", {"validador": validador})
ens.fit(Z_tr, posicoes=pos[treino], grupos=grp[treino])
s = ens.score_samples(Z_te, posicoes=pos[teste], grupos=grp[teste])
m = metricas_binarias(verdade, (s > ens.limiar_).astype(int), s)
print(f"Ensemble ({validador}): acurácia={m['acuracia']:.3f} TPR={m['tpr']:.3f} "
      f"FPR={m['fpr']:.3f} AUC={m['auc']:.3f} Jaccard={m['jaccard']:.3f}")
