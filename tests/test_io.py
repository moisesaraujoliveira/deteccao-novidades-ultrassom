import numpy as np
import pytest

from ndt_novelty.io_labview import carregar_conjunto, ler_labview_txt, salvar_labview_txt


def test_delta_x_define_fs(tmp_path):
    p = tmp_path / "a.txt"
    salvar_labview_txt(p, np.sin(np.arange(100)), fs=250e6)
    s = ler_labview_txt(p)
    assert s.fs == pytest.approx(250e6, rel=1e-5)
    assert len(s.amostras) == 100


def test_virgula_decimal_e_duas_colunas(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("Canal\tA\nDelta_X: 1,000000E-8\n0,0\t0,5\n1,0E-8\t-0,25\n")
    s = ler_labview_txt(p)
    assert s.fs == pytest.approx(100e6)
    np.testing.assert_allclose(s.amostras, [0.5, -0.25])


def test_sem_delta_x_gera_erro(tmp_path):
    p = tmp_path / "c.txt"
    p.write_text("1.0\n2.0\n3.0\n")
    with pytest.raises(ValueError, match="Delta_X"):
        ler_labview_txt(p)
    assert ler_labview_txt(p, fs=1e6).fs == 1e6


def test_fs_divergente_gera_erro(tmp_path):
    p = tmp_path / "d.txt"
    salvar_labview_txt(p, [0.0, 1.0], fs=500e6)
    with pytest.raises(ValueError, match="diverge"):
        ler_labview_txt(p, fs=100e6)


def test_conjunto_rejeita_taxas_mistas(tmp_path):
    salvar_labview_txt(tmp_path / "N" / "s1.txt", np.zeros(50), fs=250e6)
    salvar_labview_txt(tmp_path / "D" / "s1.txt", np.zeros(50), fs=100e6)
    with pytest.raises(ValueError, match="distintas"):
        carregar_conjunto(tmp_path, ["N", "D"], "N")


def test_ordem_natural_dos_arquivos(tmp_path):
    for i in (10, 2, 1):
        salvar_labview_txt(tmp_path / "N" / f"s{i}.txt", np.full(8, i), fs=1e6)
    d = carregar_conjunto(tmp_path, ["N"], "N")
    assert [a.name for a in d.arquivos] == ["s1.txt", "s2.txt", "s10.txt"]
    assert list(d.posicao) == [0, 1, 2]
