"""Tests de run_all.py: lectura de las figuras citadas en un .tex (sin Castro ni análisis)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_all  # noqa: E402

TEX = r"""
\graphicspath{{../results/}{figuras/}}
\begin{document}
\includegraphics[width=0.7\textwidth]{convergencia.png}
\includegraphics{perfil}                     % sin extensión
% \includegraphics{comentada.png}
Un 5\% de error. \includegraphics[width=0.49\textwidth]{radio.pdf}
\includegraphics[width=\textwidth]{convergencia.png}   % repetida
\end{document}
"""


def test_figuras_citadas_sin_comentarios_ni_repetidas():
    assert run_all.figuras_citadas(TEX) == ["convergencia.png", "perfil", "radio.pdf"]


def test_quitar_comentarios_respeta_el_porcentaje_escapado():
    assert run_all.quitar_comentarios(r"5\% de error % comentario") == r"5\% de error "


def test_carpetas_de_figuras(tmp_path):
    carpetas = run_all.carpetas_de_figuras(TEX, tmp_path)
    assert carpetas == [tmp_path, tmp_path / "../results/", tmp_path / "figuras/"]
    # sin \graphicspath solo se busca junto al .tex
    assert run_all.carpetas_de_figuras(r"\includegraphics{a.png}", tmp_path) == [tmp_path]


def test_buscar_figura_prueba_extensiones(tmp_path):
    (tmp_path / "perfil.png").write_bytes(b"")
    assert run_all.buscar_figura("perfil", [tmp_path]) == tmp_path / "perfil.png"
    assert run_all.buscar_figura("perfil.png", [tmp_path]) == tmp_path / "perfil.png"
    assert run_all.buscar_figura("perfil.pdf", [tmp_path]) is None
    assert run_all.buscar_figura("otra", [tmp_path]) is None


def test_figuras_que_faltan(tmp_path):
    # report/informe.tex con las figuras en results/ (como en el proyecto)
    (tmp_path / "report").mkdir()
    (tmp_path / "results").mkdir()
    tex = tmp_path / "report" / "informe.tex"
    tex.write_text("\\graphicspath{{../results/}}\n"
                   "\\includegraphics{a.png}\n\\includegraphics[width=1cm]{b}\n"
                   "% \\includegraphics{c.png}\n\\includegraphics{d.png}\n", encoding="utf-8")
    (tmp_path / "results" / "a.png").write_bytes(b"")
    (tmp_path / "results" / "b.pdf").write_bytes(b"")
    citadas, faltan = run_all.figuras_que_faltan(tex)
    assert citadas == ["a.png", "b", "d.png"]
    assert faltan == ["d.png"]


def test_casos_necesarios_incluye_el_caso_espacio_tiempo():
    casos = run_all.casos_necesarios()
    nombres = [carpeta.name for carpeta, _ in casos]
    assert len(nombres) == 37
    assert len(set(nombres)) == 37  # sin repetidos
    assert "1d_sph_n1024_L0_espaciotiempo" in nombres
    como = dict((c.name, como) for c, como in casos)["1d_sph_n1024_L0_espaciotiempo"]
    assert como == (1024, 0, 1, "espaciotiempo", ["amr.plot_per=0.0001"])


def test_casos_necesarios_incluye_los_casos_de_arranque():
    casos = dict((c.name, como) for c, como in run_all.casos_necesarios())
    assert casos["1d_sph_n1024_L0_rinit_0p03_fino"] == (
        1024, 0, 1, "rinit_0p03_fino", ["problem.r_init=0.03", "amr.plot_per=0.0001"])
    assert casos["1d_sph_n1024_L0_rinit_0p06_fino"][4] == [
        "problem.r_init=0.06", "amr.plot_per=0.0001"]
