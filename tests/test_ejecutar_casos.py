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
    comando = ec.construir_comando(32, 0)
    assert comando[0].endswith("Castro1d.gnu.ex")
    # En 1D no se añaden opciones numéricas: así coincide con los casos ya ejecutados
    assert not any(c.startswith("castro.") for c in comando)


def test_comando_1d_igual_que_el_ya_ejecutado():
    # Mismo orden que runs/1d_sph_n1024_L0/comando.txt
    assert ec.construir_comando(1024, 0, ejecutable="X") == [
        "X", "inputs.1d.sph", "amr.n_cell=1024", "amr.max_level=0", "max_step=1000000",
        "amr.plot_per=0.001", "amr.plot_int=-1"]


def test_cambios_sustituyen_plot_per_sin_repetirlo():
    comando = ec.construir_comando(1024, 0, cambios=["amr.plot_per=0.0001"])
    assert [c for c in comando if c.startswith("amr.plot_per=")] == ["amr.plot_per=0.0001"]
    assert "amr.plot_int=-1" in comando


def test_nombre_caso_2d():
    assert ec.nombre_caso(64, 0, dimension=2) == "2d_rz_n64_L0"
    assert ec.nombre_caso(16, 3, dimension=2) == "2d_rz_n16_L3"


def test_construir_comando_2d():
    comando = ec.construir_comando(128, 2, dimension=2)
    assert comando[0].endswith("Castro2d.gnu.ex")
    assert comando[1] == "inputs.2d.sph_in_cylcoords"
    # n_cell en las dos direcciones, en un solo argumento
    for parametro in ("amr.n_cell=128 128", "amr.max_level=2", "max_step=1000000",
                      "amr.plot_per=0.001", "amr.plot_int=-1",
                      # mismas opciones numéricas que usó el 1D
                      "castro.riemann_solver=0", "castro.use_flattening=1", "castro.ppm_type=1"):
        assert parametro in comando


def test_comando_2d_con_otro_resolvedor_de_riemann():
    comando = ec.construir_comando(64, 0, dimension=2, cambios=["castro.riemann_solver=1"])
    riemann = [c for c in comando if c.startswith("castro.riemann_solver=")]
    assert riemann == ["castro.riemann_solver=1"]  # sustituye al 0, no se repite
    assert "castro.use_flattening=1" in comando
    assert ec.nombre_caso(64, 0, dimension=2, sufijo="riemann1") == "2d_rz_n64_L0_riemann1"


def test_comando_3d():
    comando = ec.construir_comando(64, 0, dimension=3)
    assert comando[0].endswith("Castro3d.gnu.OMP.ex")
    assert comando[1] == "inputs.3d.sph"
    for parametro in ("amr.n_cell=64 64 64", "amr.max_level=0", "max_step=1000000",
                      "amr.plot_per=0.001", "amr.plot_int=-1", "amr.check_int=-1",
                      "castro.riemann_solver=0", "castro.use_flattening=1", "castro.ppm_type=1",
                      "geometry.prob_lo=0.25 0.25 0.25", "geometry.prob_hi=0.75 0.75 0.75",
                      "amr.plot_vars=density xmom ymom zmom rho_E rho_e",
                      "amr.derive_plot_vars=pressure x_velocity y_velocity z_velocity"):
        assert parametro in comando
    assert ec.nombre_caso(64, 0, dimension=3) == "3d_xyz_n64_L0"
    assert ec.entorno_ejecucion(3) == {"OMP_NUM_THREADS": "6"}
    assert ec.entorno_ejecucion(2) == {}


def test_plotfiles_menos_frecuentes_en_casos_3d_grandes():
    assert ec.periodo_plotfiles(64, 0, 3) == 0.001
    assert ec.periodo_plotfiles(128, 0, 3) == 0.002
    assert ec.periodo_plotfiles(16, 3, 3) == 0.002   # resolución efectiva 16·2³ = 128
    assert ec.periodo_plotfiles(16, 2, 3) == 0.001
    assert ec.periodo_plotfiles(256, 0, 2) == 0.001  # 1D y 2D no cambian
    assert "amr.plot_per=0.002" in ec.construir_comando(128, 0, dimension=3)


def test_lista_casos_2d():
    casos = ec.lista_casos(dimension=2)
    assert len(casos) == 8
    assert len(set(casos)) == 8
    assert (256, 0) in casos
    assert (16, 3) in casos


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


def test_carpeta_sedov_por_defecto_y_con_castro_home():
    sedov = Path("Exec") / "hydro_tests" / "Sedov"
    # Sin la variable (o vacía): ~/software/Castro
    assert ec.carpeta_sedov({}) == Path.home() / "software" / "Castro" / sedov
    assert ec.carpeta_sedov({"CASTRO_HOME": ""}) == Path.home() / "software" / "Castro" / sedov
    # Con la variable: esa raíz (también con ~)
    assert ec.carpeta_sedov({"CASTRO_HOME": "/opt/Castro"}) == Path("/opt/Castro") / sedov
    assert ec.carpeta_sedov({"CASTRO_HOME": "~/otro"}) == Path.home() / "otro" / sedov
