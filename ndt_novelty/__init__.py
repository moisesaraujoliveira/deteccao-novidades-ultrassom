"""ndt_novelty — detecção de novidades em sinais ultrassônicos de END.

Implementação de referência dos métodos da tese "Detecção de Novidades para
Inspeção Não Destrutiva por Ultrassom" (PPGEE/UFBA).
"""
from .detectors import (DetectorFuzzy, DetectorKMeans, DetectorLOF,
                        DetectorSVDD, DetectorVNN)
from .ensemble import EnsembleNovidade
from .evaluation import (metricas_binarias, tabela_wilcoxon,
                         validacao_cruzada)
from .io_labview import carregar_conjunto, ler_labview_txt
from .pipeline import CadeiaProcessamento, ConfigCadeia, criar_detector

__version__ = "1.0.0"

__all__ = [
    "ler_labview_txt", "carregar_conjunto", "CadeiaProcessamento",
    "ConfigCadeia", "criar_detector", "DetectorKMeans", "DetectorSVDD",
    "DetectorVNN", "DetectorLOF", "DetectorFuzzy", "EnsembleNovidade",
    "validacao_cruzada", "tabela_wilcoxon", "metricas_binarias",
]
