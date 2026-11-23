"""Tests de src/ejecutar_casos.py (no lanzan Castro)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import ejecutar_casos as ec  # noqa: E402


def test_nombre_caso():
    assert ec.nombre_caso(64, 0) == "1d_sph_n64_L0"
    assert ec.nombre_caso(32, 3) == "1d_sph_n32_L3"


def test_construir_comando():
    comando = ec.construir_comando(128, 2, ejecutable="/ruta/Castro1d.gnu.ex")
    assert comando[0] == "/ruta/Castro1d.gnu.ex"
    assert comando[1] == "inputs.1d.sph"
    for parametro in ("amr.n_cell=128", "amr.max_level=2", "max_step=1000000",
                      "amr.plot_per=0.001", "amr.plot_int=-1"):
        assert parametro in comando


def test_comando_por_defecto_usa_el_ejecutable_1d():
    assert ec.construir_comando(32, 0)[0].endswith("Castro1d.gnu.ex")


def test_lista_casos():
    casos = ec.lista_casos()
    assert len(casos) == 9
    assert len(set(casos)) == 9  # sin repetidos
    assert (1024, 0) in casos
    assert (32, 3) in casos


def test_ultimo_plotfile_elige_el_mayor_paso(tmp_path):
    # Carpetas vacías con nombres de plotfile y checkpoint
    for nombre in ("sedov_1d_sph_plt00000", "sedov_1d_sph_plt00130",
                   "sedov_1d_sph_plt00099", "sedov_1d_sph_chk00500"):
        (tmp_path / nombre).mkdir()
    assert ec.ultimo_plotfile(tmp_path).name == "sedov_1d_sph_plt00130"
    assert ec.paso_de_plotfile(tmp_path / "sedov_1d_sph_plt00130") == 130


def test_lista_plotfiles_ordenada_sin_checkpoints(tmp_path):
    for nombre in ("sedov_1d_sph_plt00130", "sedov_1d_sph_plt00000",
                   "sedov_1d_sph_plt00058", "sedov_1d_sph_chk00058"):
        (tmp_path / nombre).mkdir()
    nombres = [p.name for p in ec.lista_plotfiles(tmp_path)]
    assert nombres == ["sedov_1d_sph_plt00000", "sedov_1d_sph_plt00058", "sedov_1d_sph_plt00130"]


def test_ultimo_plotfile_sin_plotfiles(tmp_path):
    assert ec.ultimo_plotfile(tmp_path) is None
    assert ec.ultimo_plotfile(tmp_path / "no_existe") is None
