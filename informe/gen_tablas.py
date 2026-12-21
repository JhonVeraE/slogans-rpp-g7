# gen_tablas.py
# Lee los resultados de cada paso (carpeta resultados/ y evidencia/) y escribe tablas.tex
# con las tablas y valores que usa el informe (asi los numeros del informe salen de los archivos).

import json
import os
import re

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "resultados")
CORTO = {"RPP": "RPP", "MINSA_DENGUE": "MINSA", "INCA_KOLA": "IncaK", "PLUS_ENERGIA": "Plus",
         "CAJA_AREQUIPA": "CjAqp", "CAJA_ICA": "CjIca", "CARITAS": "Cárit", "INNOVA_SCHOOLS": "Innova",
         "HEYFIT": "Heyfit", "MIBANCO": "Mibco", "OTROS": "OTROS"}
ORDEN = ["RPP", "MINSA_DENGUE", "INCA_KOLA", "PLUS_ENERGIA", "CAJA_AREQUIPA", "CAJA_ICA", "CARITAS",
         "INNOVA_SCHOOLS", "HEYFIT", "MIBANCO", "OTROS"]


def e(t):
    t = str(t)
    for a, b in [("\\", "\\textbackslash{}"), ("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("$", "\\$")]:
        t = t.replace(a, b)
    return t


def macro(nombre, valor):
    return f"\\newcommand{{\\{nombre}}}{{{valor}}}\n"


def tablaSlogans():
    df = pd.read_csv(os.path.join(RES, "p11_cuadro_slogans.csv"))
    s = ""
    for i, r in df.iterrows():
        nom = f"S{i+1} {e(r.slogan)}" if r.slogan != "OTROS" else "OTROS"
        s += f"{nom} & {e(r.descripcion)} & {e(r.archivo)} & {r.inicio} & {r.termino} & {r.apariciones_etiquetadas}\\\\\\hline\n"
    return s


def tablaMuestras():
    df = pd.read_csv(os.path.join(RES, "p11_cuadro_muestras.csv")).fillna("")
    s = ""
    for slogan in ORDEN[:-1]:
        d = df[df.slogan == slogan]
        s += f"\\multicolumn{{3}}{{|l|}}{{\\textbf{{{e(slogan)}}} (espectrogramas en la Figura~\\ref{{fig:muestras_{slogan}}})}}\\\\\\hline\n"
        for _, r in d.iterrows():
            arch = e(r.archivo.replace(".wav", ""))
            s += f"M{r.muestra} & \\texttt{{\\scriptsize {arch}}} & {(e(r.texto)[:90] or "(Whisper no transcribió este tramo)")}\\\\\\hline\n"
    return s


def tablaKappa():
    log = open(os.path.join(BASE, "evidencia", "p6_kappa.log"), encoding="utf-8").read()
    m = re.findall(r"(\d+) pares de etiquetas\s+acuerdo simple = ([\d.]+)\s+kappa de Cohen = ([\d.]+)", log)
    s = macro("ParesTodos", m[0][0]) + macro("AcuerdoTodos", f"{float(m[0][1])*100:.1f}") + macro("KappaTodos", m[0][2])
    s += macro("ParesSin", m[1][0]) + macro("AcuerdoSin", f"{float(m[1][1])*100:.1f}") + macro("KappaSin", m[1][2])
    return s


def tablaCentroides():
    c = pd.read_csv(os.path.join(RES, "p8_centroides.csv"), index_col=0).loc[ORDEN]
    D = pd.read_csv(os.path.join(RES, "p8_distancias_centroides.csv"), index_col=0).loc[ORDEN, ORDEN]
    vec = {k: f"({c.loc[k, 'PC1']:.2f}, {c.loc[k, 'PC2']:.2f}, {c.loc[k, 'PC3']:.2f})" for k in ORDEN}
    cab = " & ".join(f"\\textbf{{{CORTO[k]}}}" for k in ORDEN)
    s = f"\\textbf{{Clase}} & \\textbf{{Vector 3D}} & {cab}\\\\\\hline\n"
    for i in ORDEN:
        fila = []
        for j in ORDEN:
            v = D.loc[i, j]
            celda = f"{v:.2f}"
            if i != j and v <= 2.0:
                celda = f"\\cellcolor{{rojo}}{celda}"
            elif v >= 6.0:
                celda = f"\\cellcolor{{verdeclaro}}{celda}"
            fila.append(celda)
        s += f"\\textbf{{{CORTO[i]}}} & {{\\tiny {vec[i]}}} & " + " & ".join(fila) + "\\\\\\hline\n"
    return s


def tablaRanking():
    r = pd.read_csv(os.path.join(RES, "p8_ranking_atributos.csv")).head(15)
    s = ""
    for i, x in r.iterrows():
        s += f"{i+1} & {e(x.atributo)} & {x.F_anova:.1f} & {x.p_valor:.1e} & {x.info_mutua:.3f} & {x.puesto_promedio:.1f}\\\\\\hline\n"
    return s


def tablaIndividual():
    r = pd.read_csv(os.path.join(RES, "p8_poder_individual.csv")).head(5)
    s = ""
    for _, x in r.iterrows():
        s += f"{e(x.atributo)} & {x.f1_macro_solo:.3f}\\\\\\hline\n"
    return s


def tablaConteo():
    c = pd.read_csv(os.path.join(RES, "p8_conteo_clases.csv"), index_col=0).iloc[:, 0]
    tot = c.sum()
    s = ""
    for k in ORDEN:
        s += f"{e(k)} & {c[k]} & {100*c[k]/tot:.1f}\\%\\\\\\hline\n"
    s += f"\\textbf{{Total}} & \\textbf{{{tot}}} & 100\\%\\\\\\hline\n"
    return s


def tablaEjemplo():
    d = pd.read_csv(os.path.join(RES, "p11_ejemplo_atributos.csv"), index_col=0)
    cols = list(d.columns)
    cab = " & ".join(f"\\rotatebox{{70}}{{{e(c)}}}" for c in cols)
    s = f"\\textbf{{Clase}} & {cab}\\\\\\hline\n"
    for k, fila in d.iterrows():
        s += f"{e(k)} & " + " & ".join(f"{v:.3g}" for v in fila) + "\\\\\\hline\n"
    return s


def tablaBarrido():
    r = pd.read_csv(os.path.join(RES, "p9_barrido_neuronas.csv"))
    s = ""
    for _, x in r.iterrows():
        s += f"{int(x.neuronas_medio)} & {x.f1_media:.3f} & {x.f1_desv:.3f} & {x.segundos:.0f}\\\\\\hline\n"
    return s


def tablaReporte():
    r = pd.read_csv(os.path.join(RES, "p9_reporte_clases.csv"), index_col=0)
    auc = pd.read_csv(os.path.join(RES, "p9_auc_por_clase.csv"), index_col=0).iloc[:, 0]
    s = ""
    for k in ORDEN:
        x = r.loc[k]
        s += f"{e(k)} & {x['precision']:.2f} & {x['recall']:.2f} & {x['f1-score']:.2f} & {auc[k]:.3f} & {int(x['support'])}\\\\\\hline\n"
    m = r.loc["macro avg"]
    s += f"\\textbf{{Promedio macro}} & {m['precision']:.2f} & {m['recall']:.2f} & {m['f1-score']:.2f} & {auc.mean():.3f} & {int(m['support'])}\\\\\\hline\n"
    return s


def tablaConfusion():
    cm = pd.read_csv(os.path.join(RES, "p9_matriz_confusion.csv"), index_col=0).loc[ORDEN, ORDEN]
    cab = " & ".join(f"\\textbf{{{CORTO[k]}}}" for k in ORDEN)
    s = f"\\textbf{{real \\textbackslash\\ predicho}} & {cab}\\\\\\hline\n"
    for i in ORDEN:
        fila = [f"\\cellcolor{{verdeclaro}}{cm.loc[i, j]}" if i == j else (f"\\cellcolor{{rojo}}{cm.loc[i, j]}" if cm.loc[i, j] >= 10 else str(cm.loc[i, j])) for j in ORDEN]
        s += f"\\textbf{{{CORTO[i]}}} & " + " & ".join(fila) + "\\\\\\hline\n"
    return s


def macrosModelo():
    log = open(os.path.join(BASE, "evidencia", "p9_modelo.log"), encoding="utf-8").read()
    m = re.search(r"\{[^{}]*\"accuracy\"[^{}]*\}", log)
    if not m:      # el entrenamiento todavia no termina
        return "".join(macro(n, "??") for n in ["NeuronasElegidas", "Accuracy", "FMacro", "AucMacro",
                                               "FaCinco", "FaOcho", "FaNueve", "FaNoventaCinco"])
    j = json.loads(m.group(0))
    n = re.search(r"neuronas elegidas en la capa del medio: (\d+)", log).group(1)
    s = macro("NeuronasElegidas", n) + macro("Accuracy", f"{j['accuracy']*100:.1f}")
    s += macro("FMacro", f"{j['f1_macro']:.3f}") + macro("AucMacro", f"{j['auc_macro']:.3f}")
    for u, nom in [("0.5", "FaCinco"), ("0.8", "FaOcho"), ("0.9", "FaNueve"), ("0.95", "FaNoventaCinco")]:
        s += macro(nom, f"{j[f'falsa_alarma_otros_umbral_{u}']*100:.1f}")
    return s


def tablaReglas():
    r = pd.read_csv(os.path.join(BASE, "resultados", "p12_regla_conteo.csv"))
    pct = lambda v: f"{100 * v:.0f}\\%"
    filas = []
    for _, f in r.iterrows():
        nombre = f.regla.replace(">=", "$\\geq$").replace("(actual)", "(primera versión)")
        if nombre.startswith("E:"):
            nombre = "\\textbf{" + nombre + " (elegida)}"
        filas.append(f"{nombre} & {pct(f.HEYFIT)} & {pct(f.MIBANCO)} & {pct(f.CARITAS)} & {pct(f.CAJA_AREQUIPA)} & "
                     f"{pct(f.recall_medio)} & {f.falsas_por_hora:.1f}\\\\\\hline")
    return "\n".join(filas)


def tablaContinua():
    r = pd.read_csv(os.path.join(RES, "p13_evaluacion.csv"))
    a = r[r.regla == "actual"]
    filas = ""
    for _, f in a.iterrows():
        nom = "\\textbf{Total}" if f.slogan == "TOTAL" else e(f.slogan)
        filas += f"{nom} & {f.reales} & {f.detectadas_pct}\\% & {f.contadas} & {f.falsas}\\\\\\hline\n"
    nombres = {"actual": "Actual: huella en los 10 slogans", "parcial": "Huella solo en Mibanco y Cáritas", "anterior": "Sin huella", "solo2": "Siempre 2 bloques",
               "traslape2": "Salto 0.5 s, 2 ventanas", "traslape3": "Salto 0.5 s, 3 ventanas"}
    reglas = ""
    for k, nom in nombres.items():
        d = r[r.regla == k].set_index("slogan")
        reglas += (f"{nom} & {d.loc['TOTAL'].detectadas_pct}\\% & {d.loc['CARITAS'].detectadas_pct}\\% & "
                   f"{d.loc['MIBANCO'].detectadas_pct}\\% & {d.loc['TOTAL'].falsas_por_hora}\\\\\\hline\n")
    t = a[a.slogan == "TOTAL"].iloc[0]
    tr = r[(r.regla == "traslape2") & (r.slogan == "TOTAL")].iloc[0]
    ant = r[r.regla == "anterior"].set_index("slogan")
    act = a.set_index("slogan")
    t_ant = ant.loc["TOTAL"]
    extra = (macro("AntFalsasTotal", t_ant.falsas) + macro("AntContadasTotal", t_ant.contadas)
             + macro("AntFalsasHora", t_ant.falsas_por_hora) + macro("AntDet", t_ant.detectadas_pct)
             + macro("PlusAntFalsas", ant.loc["PLUS_ENERGIA"].falsas) + macro("RppAntFalsas", ant.loc["RPP"].falsas)
             + macro("CajaAntFalsas", ant.loc["CAJA_AREQUIPA"].falsas)
             + macro("RealesTotal", act.loc["TOTAL"].reales))
    txt = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados", "p13_rpp_texto.csv")).set_index("referencia")
    extra += (macro("RppVeces", txt.loc["varias grabaciones"].veces_texto) + macro("RppUna", txt.loc["una grabacion"].detectadas_pct)
              + macro("RppVarias", txt.loc["varias grabaciones"].detectadas_pct) + macro("RppGrab", txt.loc["varias grabaciones"].grabaciones))
    return (extra + macro("TablaContinua", filas) + macro("TablaContinuaReglas", reglas) + macro("ContDet", t.detectadas_pct)
            + macro("ContContadas", t.contadas) + macro("ContFalsas", t.falsas) + macro("ContFalsasHora", t.falsas_por_hora)
            + macro("TraslapeDet", tr.detectadas_pct) + macro("TraslapeFalsasHora", tr.falsas_por_hora))


def mainProcess():
    out = "% generado por gen_tablas.py\n"
    out += macro("TablaSlogans", tablaSlogans())
    out += macro("TablaMuestras", tablaMuestras())
    out += tablaKappa()
    out += macro("TablaCentroides", tablaCentroides())
    out += macro("TablaRanking", tablaRanking())
    out += macro("TablaIndividual", tablaIndividual())
    out += macro("TablaConteo", tablaConteo())
    out += macro("TablaEjemplo", tablaEjemplo())
    out += macro("TablaBarrido", tablaBarrido())
    out += macro("TablaReporte", tablaReporte())
    out += macro("TablaConfusion", tablaConfusion())
    out += macro("TablaReglas", tablaReglas())
    out += macrosModelo()
    out += tablaContinua()
    with open(os.path.join(BASE, "informe", "tablas.tex"), "w", encoding="utf-8") as f:
        f.write(out)
    print("tablas.tex listo")


if __name__ == "__main__":
    mainProcess()
