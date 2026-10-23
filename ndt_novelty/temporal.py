"""Validação temporal das sequências de escores ao longo da varredura.

O validador recebe, para cada posição t da varredura, o vetor de escores
calibrados dos m detectores-base, p_t em [0, 1]^m. Uma rede LSTM é treinada
SOMENTE com sequências normais para prever p_t a partir da janela
(p_{t-W}, ..., p_{t-1}). Em operação, o erro de previsão mede o quanto a
dinâmica local dos escores destoa da dinâmica normal: indicações isoladas
e espúrias tendem a produzir erro pontual, enquanto um defeito com extensão
espacial produz erro persistente.

Limitação conhecida e tratada: um previsor de um passo, diante de uma
sequência longa e fora da distribuição de treino (ex.: escores
persistentemente próximos de 1 em uma região defeituosa extensa), pode
extrapolar por persistência — "copiar" a entrada — e devolver erro baixo.
Para que a validação temporal nunca enfraqueça uma indicação sustentada,
o escore temporal é o máximo entre (i) o erro de previsão calibrado e
(ii) a média móvel causal calibrada do escore fundido (persistência).

Também é fornecida uma alternativa sem PyTorch (apenas a média móvel
causal), útil como linha de base.
"""
from __future__ import annotations

import numpy as np

from .detectors.base import calibrar_ecdf


def janelas(P: np.ndarray, W: int):
    """Janelas deslizantes causais com preenchimento pela primeira linha.

    Devolve (entradas (n, W, m), alvos (n, m)) para t = 0..n-1.
    """
    P = np.asarray(P, dtype=float)
    pad = np.repeat(P[:1], W, axis=0)
    Pp = np.vstack([pad, P])
    entradas = np.stack([Pp[t:t + W] for t in range(len(P))])
    return entradas, P


class ValidadorMediaMovel:
    """Linha de base: média móvel causal do escore fundido."""

    nome = "media_movel"

    def __init__(self, janela: int = 5):
        self.janela = janela

    def fit(self, sequencias_normais: list[np.ndarray]):
        ref = np.concatenate([self._seq(s) for s in sequencias_normais])
        self.referencia_ = ref
        return self

    def _seq(self, P):
        f = np.asarray(P, dtype=float).mean(axis=1)
        c = np.cumsum(np.insert(f, 0, 0.0))
        idx = np.arange(1, len(f) + 1)
        ini = np.maximum(idx - self.janela, 0)
        return (c[idx] - c[ini]) / (idx - ini)

    def escore(self, P: np.ndarray) -> np.ndarray:
        return calibrar_ecdf(self.referencia_, self._seq(P))


class ValidadorLSTM:
    """Previsor LSTM de um passo treinado em sequências normais."""

    nome = "lstm"

    def __init__(self, janela: int = 5, n_ocultos: int = 16, n_camadas: int = 1,
                 epocas: int = 200, taxa_aprendizado: float = 1e-2,
                 fracao_calibracao: float = 0.25, decaimento_pesos: float = 1e-3,
                 usar_persistencia: bool = True,
                 semente: int = 0, dispositivo: str = "cpu"):
        """
        fracao_calibracao : fração final de cada sequência normal reservada
            (não usada no treino da rede) para estimar a distribuição de
            referência do erro de previsão. Evita que o erro de treino,
            otimista, defina o limiar.
        """
        self.janela, self.n_ocultos, self.n_camadas = janela, n_ocultos, n_camadas
        self.epocas, self.taxa_aprendizado = epocas, taxa_aprendizado
        self.semente, self.dispositivo = semente, dispositivo
        self.fracao_calibracao = fracao_calibracao
        self.decaimento_pesos = decaimento_pesos
        self.usar_persistencia = usar_persistencia

    def _construir(self, m: int):
        import torch
        from torch import nn

        class Rede(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(m, self.n_ocultos, self.n_camadas, batch_first=True)
                s.saida = nn.Linear(self.n_ocultos, m)

            def forward(s, x):
                h, _ = s.lstm(x)
                return torch.sigmoid(s.saida(h[:, -1]))

        return Rede()

    def fit(self, sequencias_normais: list[np.ndarray]):
        try:
            import torch
        except ImportError as e:  # pragma: no cover
            raise ImportError("ValidadorLSTM requer PyTorch (pip install torch). "
                              "Use validador='media_movel' como alternativa.") from e
        torch.manual_seed(self.semente)
        treino, calib = [], []
        for s in sequencias_normais:
            n_cal = int(round(self.fracao_calibracao * len(s)))
            if n_cal >= 2 and len(s) - n_cal > self.janela:
                treino.append(s[:-n_cal])
                calib.append(s[-(n_cal + self.janela):])   # inclui contexto
            else:
                treino.append(s)
        Xs, Ys = zip(*(janelas(s, self.janela) for s in treino))
        X = torch.tensor(np.concatenate(Xs), dtype=torch.float32, device=self.dispositivo)
        Y = torch.tensor(np.concatenate(Ys), dtype=torch.float32, device=self.dispositivo)
        self.m_ = X.shape[2]
        self.rede_ = self._construir(self.m_).to(self.dispositivo)
        opt = torch.optim.Adam(self.rede_.parameters(), lr=self.taxa_aprendizado,
                               weight_decay=self.decaimento_pesos)
        perda = torch.nn.MSELoss()
        self.rede_.train()
        self.historico_ = []
        for _ in range(self.epocas):
            opt.zero_grad()
            L = perda(self.rede_(X), Y)
            L.backward()
            opt.step()
            self.historico_.append(float(L.detach()))
        self.rede_.eval()
        if calib:
            self.referencia_ = np.concatenate(
                [self._erro(s)[self.janela:] for s in calib])
        else:
            self.referencia_ = np.concatenate([self._erro(s) for s in treino])
        self.persistencia_ = (ValidadorMediaMovel(self.janela).fit(sequencias_normais)
                              if self.usar_persistencia else None)
        return self

    def _erro(self, P: np.ndarray) -> np.ndarray:
        import torch
        X, Y = janelas(P, self.janela)
        with torch.no_grad():
            pred = self.rede_(torch.tensor(X, dtype=torch.float32,
                                           device=self.dispositivo)).cpu().numpy()
        # erro com sinal positivo apenas quando o escore observado excede o
        # previsto: queda de escore não é indício de defeito
        return np.sqrt(np.mean(np.clip(Y - pred, 0.0, None) ** 2, axis=1))

    def escore(self, P: np.ndarray) -> np.ndarray:
        r = calibrar_ecdf(self.referencia_, self._erro(P))
        if self.persistencia_ is None:
            return r
        return np.maximum(r, self.persistencia_.escore(P))


def criar_validador(tipo: str | None, **kw):
    if tipo is None or tipo == "nenhum":
        return None
    if tipo == "lstm":
        return ValidadorLSTM(**kw)
    if tipo == "media_movel":
        return ValidadorMediaMovel(janela=kw.get("janela", 5))
    raise ValueError(f"Validador desconhecido: {tipo}")
