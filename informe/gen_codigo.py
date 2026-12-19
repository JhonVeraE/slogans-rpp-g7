# gen_codigo.py
# Genera codigo.tex: cada funcion de cada script en un "cuadro" numerado (Courier New 8),
# y cuadros.csv con el numero de cuadro de cada funcion para citarlo desde el informe.

import ast
import csv
import os
import re

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVOS = ["main.py", "comun.py", "p1_grabar.py", "p2_convertir.py", "p3_transcribir.py",
            "p4_candidatos.py", "p4b_referencias.py", "p4c_fragmentos.py", "p4d_cargar_supabase.py",
            "p5_segmentar.py", "p6_etiquetar.py", "p7_atributos.py", "p8_eda_pca.py",
            "p9_modelo.py", "p10_web.py", "p10b_exportar_web.py", "p11_figuras_informe.py", "p12_regla_conteo.py",
            "web_navegador/atributos.js", "web_navegador/app.js"]


def escapar(t):
    return t.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("&", "\\&").replace("#", "\\#")


def bloques(ruta):
    fuente = open(ruta, encoding="utf-8").read().replace("\t", "    ")
    lineas = fuente.split("\n")
    arbol = ast.parse(fuente)
    salida = []
    primero = arbol.body[0].lineno if arbol.body else 1
    usados = set()
    for nodo in arbol.body:
        if isinstance(nodo, (ast.FunctionDef, ast.ClassDef)):
            ini = (nodo.decorator_list[0].lineno if nodo.decorator_list else nodo.lineno) - 1
            salida.append((nodo.name, "\n".join(lineas[ini:nodo.end_lineno]).rstrip()))
            usados.update(range(ini, nodo.end_lineno))
    resto = [l for i, l in enumerate(lineas) if i not in usados]
    # cabecera: comentarios, imports y constantes (todo lo que no es funcion)
    texto = "\n".join(resto).strip("\n")
    while "\n\n\n" in texto:
        texto = texto.replace("\n\n\n", "\n\n")
    return [("cabecera y constantes", texto)] + salida


def bloquesJS(ruta):
    # funciones de JavaScript: desde "function nombre(" hasta que se cierran sus llaves
    lineas = open(ruta, encoding="utf-8").read().replace("\t", "    ").split("\n")
    salida, usados, i = [], set(), 0
    while i < len(lineas):
        m = re.match(r"^\s{0,2}(?:async\s+)?function\s+(\w+)\s*\(", lineas[i])
        if not m:
            i += 1
            continue
        ini = i
        while ini > 0 and lineas[ini - 1].strip().startswith("//"):   # comentarios pegados arriba
            ini -= 1
        prof, j, abierto = 0, i, False
        while j < len(lineas):
            prof += lineas[j].count("{") - lineas[j].count("}")
            abierto = abierto or "{" in lineas[j]
            if abierto and prof <= 0:
                break
            j += 1
        salida.append((m.group(1), "\n".join(lineas[ini:j + 1]).rstrip()))
        usados.update(range(ini, j + 1))
        i = j + 1
    resto = "\n".join(l for k, l in enumerate(lineas) if k not in usados).strip("\n")
    while "\n\n\n" in resto:
        resto = resto.replace("\n\n\n", "\n\n")
    return [("cabecera y constantes", resto)] + salida


def mainProcess():
    n = 0
    tex, tabla = [], []
    for a in ARCHIVOS:
        tex.append(f"\\subsection*{{{escapar(a)}}}")
        ruta = os.path.join(BASE, a)
        for nombre, codigo in (bloquesJS(ruta) if a.endswith(".js") else bloques(ruta)):
            n += 1
            tabla.append([n, a, nombre])
            titulo = escapar(f"{a} :: {nombre}")
            tex.append(f"\\begin{{cuadro}}{{{n}}}{{{titulo}}}\\label{{cod:{os.path.splitext(os.path.basename(a))[0]}:{nombre.split()[0]}}}")
            tex.append("\\begin{Verbatim}[fontsize=\\fontsize{8}{9.2}\\selectfont]")
            tex.append(codigo)
            tex.append("\\end{Verbatim}")
            tex.append("\\end{cuadro}")
    with open(os.path.join(BASE, "informe", "codigo.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))
    with open(os.path.join(BASE, "informe", "cuadros.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["cuadro", "archivo", "funcion"]] + tabla)
    print(n, "cuadros de codigo")


if __name__ == "__main__":
    mainProcess()
