# p12_regla_conteo.py
# Paso 12: elijo la regla con la que la web cuenta una "aparicion" de un slogan
#   - uso las probabilidades fuera de fold (cada bloque predicho por la red que no lo vio)
#   - para cada emision etiquetada de un slogan veo si la regla la detecta (recall de apariciones)
#   - en los fragmentos OTROS simulo la regla y cuento apariciones falsas por hora de audio
#   - asi comparo la regla de "2 bloques seguidos" con reglas que aceptan 1 bloque muy seguro,
#     porque los slogans cortos (Heyfit, Caritas, Mibanco ~1.1-1.3 s) casi siempre caen en 1 solo bloque

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from comun import BASE
from p9_modelo import validacionCruzada

CARPETA_RES = os.path.join(BASE, "resultados")
JUNTAR = 4

# cada regla: (umbral de un bloque, bloques minimos, umbral para aceptar 1 solo bloque)
REGLAS = {
    "A: p>=0.8 y 2 bloques (actual)": (0.8, 2, None),
    "B: p>=0.8 y 1 bloque": (0.8, 1, None),
    "C: 2 bloques con p>=0.8 o 1 bloque con p>=0.95": (0.8, 2, 0.95),
    "D: 2 bloques con p>=0.8 o 1 bloque con p>=0.99": (0.8, 2, 0.99),
    "E: como A, y en slogans cortos 1 bloque con p>=0.95": (0.8, 2, 0.95, "cortos"),
    "F: como A, y en slogans cortos 1 bloque con p>=0.99": (0.8, 2, 0.99, "cortos"),
}
# slogans cuya duracion mediana marcada por el grupo es menor a 1.5 s: casi siempre caben en 1 bloque
CORTOS = {"CAJA_AREQUIPA", "CARITAS", "HEYFIT", "MIBANCO"}


def probabilidadesFueraDeFold(k, n_medio):
    ruta = os.path.join(CARPETA_RES, "p12_prob_fuera_de_fold.csv")
    if os.path.exists(ruta):
        return pd.read_csv(ruta)
    df = pd.read_csv(os.path.join(BASE, f"dataset_k{k}_preparado.csv"))
    atributos = [c for c in df.columns if c not in ("archivo", "grupo", "etiqueta")]
    enc = LabelEncoder().fit(df.etiqueta)
    _, prob = validacionCruzada(df[atributos].values, enc.transform(df.etiqueta), df.grupo.values, n_medio)
    out = df[["archivo", "grupo", "etiqueta"]].copy()
    out[list(enc.classes_)] = prob
    seg = pd.read_csv(os.path.join(BASE, f"etiquetas_segmentos_k{k}.csv"))[["archivo", "hora", "inicio", "fragmento"]]
    out = out.merge(seg, on="archivo", how="left")
    out.to_csv(ruta, index=False)
    return out


def apariciones(filas, clases, regla):
    # filas: bloques de una misma secuencia, ordenados por tiempo; misma logica que la web
    u, minimo, u_solo = regla[:3]
    solo_cortos = len(regla) > 3
    apar, abierta = [], None
    for _, r in filas.iterrows():
        p = r[clases].values.astype(float)
        i = int(p.argmax())
        c = clases[i] if (clases[i] != "OTROS" and p[i] >= u) else "OTROS"
        t = r.inicio
        if c != "OTROS":
            if abierta and abierta["c"] == c and t - abierta["fin"] <= JUNTAR:
                abierta["fin"] = t; abierta["n"] += 1; abierta["pmax"] = max(abierta["pmax"], p[i])
            else:
                if abierta: apar.append(abierta)
                abierta = {"c": c, "ini": t, "fin": t, "n": 1, "pmax": p[i]}
        elif abierta and t - abierta["fin"] > JUNTAR:
            apar.append(abierta); abierta = None
    if abierta: apar.append(abierta)
    return [a for a in apar if a["n"] >= minimo or
            (u_solo is not None and a["pmax"] >= u_solo and (not solo_cortos or a["c"] in CORTOS))]


def mainProcess(argv):
    k = float(argv[1]) if len(argv) > 1 else 1.0
    n_medio = int(argv[2]) if len(argv) > 2 else 8
    d = probabilidadesFueraDeFold(k, n_medio)
    clases = [c for c in d.columns if c not in ("archivo", "grupo", "etiqueta", "hora", "inicio", "fragmento")]
    d = d.sort_values(["hora", "inicio"])
    consenso = json.load(open(os.path.join(CARPETA_RES, "consenso_fragmentos.json"), encoding="utf-8"))
    slogans = [c for c in clases if c != "OTROS"]
    filas = []
    for nombre, regla in REGLAS.items():
        # recall: cada emision etiquetada de un slogan (grupo) se cuenta si hay una aparicion de ESE slogan
        # usando los bloques del fragmento donde esta (el slogan con algo de contexto)
        det = {s: [0, 0] for s in slogans}
        for g, b in d[d.etiqueta != "OTROS"].groupby("grupo"):
            s = b.etiqueta.iloc[0]
            frag = d[d.fragmento.isin(b.fragmento.unique())]
            ap = apariciones(frag, clases, regla)
            det[s][1] += 1
            det[s][0] += any(a["c"] == s for a in ap)
        # falsas: apariciones en fragmentos que el grupo marco como OTROS (consenso); un fragmento con un
        # slogan muy corto puede tener todos sus bloques OTROS (el slogan no cubre la mitad de un bloque),
        # y ahi detectar el slogan no es una falsa alarma
        falsas, segundos = 0, 0
        for f, b in d.groupby("fragmento"):
            if (b.etiqueta != "OTROS").any() or consenso.get(f, {}).get("etiqueta") != "OTROS":
                continue
            falsas += len(apariciones(b, clases, regla))
            segundos += len(b)
        fila = {"regla": nombre}
        fila.update({s: round(det[s][0] / max(det[s][1], 1), 2) for s in slogans})
        fila["recall_medio"] = round(np.mean([det[s][0] / max(det[s][1], 1) for s in slogans]), 3)
        fila["falsas_por_hora"] = round(falsas / segundos * 3600, 2)
        filas.append(fila)
    r = pd.DataFrame(filas)
    pd.set_option("display.width", 250)
    print(r.to_string(index=False))
    r.to_csv(os.path.join(CARPETA_RES, "p12_regla_conteo.csv"), index=False)


if __name__ == "__main__":
    mainProcess(sys.argv)
