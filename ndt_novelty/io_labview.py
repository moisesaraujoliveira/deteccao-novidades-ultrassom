"""Leitura de sinais ultrassônicos exportados pelo LabVIEW (.txt).

A taxa de amostragem NUNCA é fixada no código: ela é lida do campo
``Delta_X`` do cabeçalho de cada arquivo (fs = 1 / Delta_X). Arquivos sem
``Delta_X`` geram erro, a menos que o usuário informe ``fs`` explicitamente.

Formato aceito (tolerante a variações comuns de exportação):

    t0          0.000000E+0
    Delta_X     2.000000E-9
    ...
    0.0123
    0.0150
    ...

Linhas numéricas com mais de uma coluna (ex.: tempo e amplitude) também são
aceitas; por padrão usa-se a última coluna. Vírgula decimal é convertida.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_DELTA_X_RE = re.compile(r"^\s*delta[\s_]*x\b[\s:=\t]*(.*)$", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][-+]?\d+)?")


@dataclass
class SinalUS:
    """Um A-scan com seus metadados."""

    amostras: np.ndarray
    fs: float
    arquivo: Path
    classe: str | None = None
    posicao: int | None = None
    cabecalho: dict = field(default_factory=dict)

    @property
    def dt(self) -> float:
        return 1.0 / self.fs


def _para_float(token: str) -> float:
    return float(token.replace(",", "."))


def _linha_numerica(linha: str) -> list[float] | None:
    partes = [p for p in re.split(r"[\t; ]+", linha.strip()) if p]
    if not partes:
        return None
    valores = []
    for p in partes:
        if not _NUM_RE.fullmatch(p):
            return None
        valores.append(_para_float(p))
    return valores


def ler_labview_txt(caminho: str | Path, coluna: int = -1,
                    fs: float | None = None) -> SinalUS:
    """Lê um arquivo .txt do LabVIEW e devolve um :class:`SinalUS`.

    Parâmetros
    ----------
    caminho : arquivo de texto.
    coluna : índice da coluna de amplitude nas linhas de dados (padrão: última).
    fs : taxa de amostragem em Hz. Use apenas se o arquivo não tiver
        ``Delta_X``; se ambos existirem e divergirem, gera erro.
    """
    caminho = Path(caminho)
    cabecalho: dict[str, str] = {}
    delta_x = None
    dados: list[float] = []

    with caminho.open("r", encoding="utf-8", errors="replace") as fh:
        for linha in fh:
            if not linha.strip():
                continue
            m = _DELTA_X_RE.match(linha)
            if m:
                nums = _NUM_RE.findall(m.group(1))
                if not nums:
                    raise ValueError(f"{caminho}: campo Delta_X sem valor numérico")
                delta_x = _para_float(nums[0])
                cabecalho["Delta_X"] = nums[0]
                continue
            valores = _linha_numerica(linha)
            if valores is None:
                chave, _, resto = linha.strip().partition("\t")
                cabecalho[chave.strip()] = resto.strip()
                continue
            dados.append(valores[coluna] if len(valores) > 1 else valores[0])

    if not dados:
        raise ValueError(f"{caminho}: nenhuma amostra numérica encontrada")

    if delta_x is not None:
        if delta_x <= 0:
            raise ValueError(f"{caminho}: Delta_X inválido ({delta_x})")
        fs_arquivo = 1.0 / delta_x
        if fs is not None and not np.isclose(fs, fs_arquivo, rtol=1e-6):
            raise ValueError(
                f"{caminho}: fs informado ({fs:g} Hz) diverge do Delta_X "
                f"({fs_arquivo:g} Hz)")
        fs = fs_arquivo
    elif fs is None:
        raise ValueError(
            f"{caminho}: cabeçalho sem Delta_X. Informe fs explicitamente.")

    return SinalUS(np.asarray(dados, dtype=float), float(fs), caminho,
                   cabecalho=cabecalho)


def _chave_natural(p: Path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


@dataclass
class ConjuntoUS:
    """Conjunto de sinais com rótulos e posição de varredura."""

    X: np.ndarray            # (n_sinais, n_amostras)
    y: np.ndarray            # rótulo textual da classe
    novidade: np.ndarray     # 0 = normal, 1 = defeito
    posicao: np.ndarray      # índice de aquisição dentro da classe
    fs: float
    arquivos: list[Path]
    classe_normal: str

    def __len__(self) -> int:
        return len(self.y)


def carregar_conjunto(raiz: str | Path, classes: Sequence[str],
                      classe_normal: str, n_amostras: int | None = None,
                      padrao: str = "*.txt", coluna: int = -1,
                      fs: float | None = None) -> ConjuntoUS:
    """Carrega uma estrutura ``raiz/<classe>/*.txt``.

    Todos os arquivos devem ter a mesma taxa de amostragem (lida do Delta_X).
    Sinais são truncados (ou preenchidos com zeros) para ``n_amostras``; se
    ``None``, usa-se o menor comprimento encontrado.
    """
    raiz = Path(raiz)
    if classe_normal not in classes:
        raise ValueError("classe_normal deve estar em classes")

    sinais: list[SinalUS] = []
    for classe in classes:
        pasta = raiz / classe
        if not pasta.is_dir():
            raise FileNotFoundError(f"Pasta de classe ausente: {pasta}")
        arquivos = sorted(pasta.glob(padrao), key=_chave_natural)
        if not arquivos:
            raise FileNotFoundError(f"Nenhum arquivo {padrao} em {pasta}")
        for i, arq in enumerate(arquivos):
            s = ler_labview_txt(arq, coluna=coluna, fs=fs)
            s.classe, s.posicao = classe, i
            sinais.append(s)

    taxas = np.array([s.fs for s in sinais])
    if not np.allclose(taxas, taxas[0], rtol=1e-6):
        distintas = sorted({round(t) for t in taxas})
        raise ValueError(
            f"Taxas de amostragem distintas no conjunto: {distintas} Hz. "
            "Separe os arquivos por configuração de aquisição.")

    comp = min(len(s.amostras) for s in sinais) if n_amostras is None else n_amostras
    X = np.zeros((len(sinais), comp))
    for i, s in enumerate(sinais):
        n = min(comp, len(s.amostras))
        X[i, :n] = s.amostras[:n]

    y = np.array([s.classe for s in sinais])
    return ConjuntoUS(
        X=X, y=y, novidade=(y != classe_normal).astype(int),
        posicao=np.array([s.posicao for s in sinais]), fs=float(taxas[0]),
        arquivos=[s.arquivo for s in sinais], classe_normal=classe_normal)


def salvar_labview_txt(caminho: str | Path, amostras: Iterable[float],
                       fs: float, t0: float = 0.0) -> None:
    """Grava um sinal no mesmo formato lido por :func:`ler_labview_txt`."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as fh:
        fh.write(f"t0\t{t0:.6E}\n")
        fh.write(f"Delta_X\t{1.0 / fs:.6E}\n")
        for v in amostras:
            fh.write(f"{v:.6E}\n")
