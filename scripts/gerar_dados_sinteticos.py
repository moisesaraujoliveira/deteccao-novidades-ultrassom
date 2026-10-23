#!/usr/bin/env python3
"""Gera pastas de A-scans sintéticos no formato LabVIEW (.txt com Delta_X).

Servem para testar a instalação sem os dados experimentais da tese.

    python scripts/gerar_dados_sinteticos.py --experimento exp1 --saida dados_sinteticos/exp1
    python scripts/gerar_dados_sinteticos.py --experimento exp2 --saida dados_sinteticos/exp2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ndt_novelty.sintetico import EXPERIMENTOS, gerar_pastas  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experimento", choices=sorted(EXPERIMENTOS), default="exp1")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-por-classe", type=int, default=None)
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args(argv)
    destino = gerar_pastas(a.saida, a.experimento, a.n_por_classe, semente=a.semente)
    print(f"Dados sintéticos ({a.experimento}) gravados em {destino.resolve()}")


if __name__ == "__main__":
    main()
