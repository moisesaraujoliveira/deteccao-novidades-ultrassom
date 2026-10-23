"""Detectores de novidade (escore maior = mais novo)."""
from .base import DetectorNovidade, calibrar_ecdf
from .fuzzy import DetectorFuzzy
from .kmeans import DetectorKMeans
from .lof import DetectorLOF
from .svdd import DetectorSVDD
from .vnn import DetectorVNN

__all__ = ["DetectorNovidade", "calibrar_ecdf", "DetectorKMeans",
           "DetectorSVDD", "DetectorVNN", "DetectorLOF", "DetectorFuzzy"]
