# p13_evaluacion_continua.py
# Paso 13: pruebo el modelo como trabaja la web, sobre las 25 horas grabadas
#   - clasifico cada bloque de 1 s (tambien con salto de 0.5 s para probar traslape)
#   - las apariciones reales las busco con la huella de audio (similitud >= 0.85)
#   - una deteccion es FALSA si no coincide con la huella y ademas la frase del
#     slogan no aparece en la transcripcion de ese momento

import collections
import csv
import json
import os

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from comun import BASE, SR, huella, leerAudio, listaHoras, nombreHora, normalizarTexto, plantillasSlogans
from p4_candidatos import buscarPlantilla, leerPalabras, similitud
from p7_atributos import SLOGANS_FINALES, atributosSegmento

CARPETA_RES = os.path.join(BASE, "resultados")
RUTA_PROB = os.path.join(BASE, "cache", "p13_prob.npz")
SALTO = 0.5
CORTOS = {"HEYFIT", "MIBANCO", "CARITAS", "CAJA_AREQUIPA"}
FRASE = {"RPP": ["rpp"], "MINSA_DENGUE": ["tu vida", "dengue"], "INCA_KOLA": ["sabe mas", "inca"],
         "PLUS_ENERGIA": ["energia"], "CAJA_AREQUIPA": ["credito hoy", "arequipa"],
         "CAJA_ICA": ["progreso", "caja ica"], "CARITAS": ["corazon", "caritas"],
         "INNOVA_SCHOOLS": ["vida real", "innova"], "HEYFIT": ["gaseosa", "fit"],
         "MIBANCO": ["credicorp", "credit corp", "respaldo de", "mibanco", "mi banco"]}
UMBRAL_HUELLA = 0.85
# cada regla: (segundos entre bloques, bloques minimos, probabilidad para aceptar 1 solo bloque,
#              slogans que ademas se comparan con la huella del anuncio real)
REGLAS = {"actual": (1.0, 2, 0.95, set(SLOGANS_FINALES)), "parcial": (1.0, 2, 0.95, {"MIBANCO", "CARITAS"}),
          "anterior": (1.0, 2, 0.95, set()), "solo2": (1.0, 2, None, set()),
          "traslape2": (0.5, 2, None, set()), "traslape3": (0.5, 3, None, set())}

def probabilidadesHora(ruta):
    m = joblib.load(os.path.join(BASE, "modelo", "modelo_slogans.joblib"))
    y, _ = sf.read(ruta, dtype="float32")
    inicios = range(0, len(y) - SR + 1, int(SR * SALTO))
    X = []
    for a in inicios:
        d = atributosSegmento(y[a:a + SR])
        X.append([d[c] for c in m["atributos"]])
    p = m["red"].predict_proba(m["escala"].transform(np.nan_to_num(np.array(X))))
    silencio = np.array([np.abs(y[a:a + SR]).max() < 1e-4 for a in inicios])
    p[silencio] = 0
    p[silencio, list(m["clases"]).index("OTROS")] = 1
    return nombreHora(ruta), list(m["clases"]), p.astype(np.float32)


def probabilidades():
    if not os.path.exists(RUTA_PROB):
        res = Parallel(n_jobs=-2)(delayed(probabilidadesHora)(r) for r in listaHoras())
        np.savez_compressed(RUTA_PROB, clases=res[0][1], **{h: p for h, _, p in res})
    z = np.load(RUTA_PROB)
    return [str(c) for c in z["clases"]], {h: z[h] for h in z.files if h != "clases"}


def aparicionesReales():
    reales = {}
    with open(os.path.join(BASE, "slogans.csv"), encoding="utf-8") as f:
        for s in csv.DictReader(f):
            if s["nombre"] in SLOGANS_FINALES:
                reales[s["nombre"]] = buscarPlantilla(s["hora"], float(s["inicio"]), float(s["fin"]))
    return reales


def detectar(prob, clases, paso, minimo, solo, fase):
    # la misma logica que la web: probabilidad >= 0.8 y se juntan huecos de 4 s o menos
    lista, abierta = [], None
    for i in range(fase, len(prob), int(round(paso / SALTO))):
        t, j = i * SALTO, int(prob[i].argmax())
        c, p = clases[j], float(prob[i][j])
        if c != "OTROS" and p >= 0.8:
            if abierta and abierta["c"] == c and t - abierta["fin"] <= 4:
                abierta["fin"], abierta["n"], abierta["p"] = t, abierta["n"] + 1, max(abierta["p"], p)
            else:
                if abierta:
                    lista.append(abierta)
                abierta = {"c": c, "ini": t, "fin": t, "n": 1, "p": p}
        elif abierta and t - abierta["fin"] > 4:
            lista.append(abierta)
            abierta = None
    if abierta:
        lista.append(abierta)
    return [a for a in lista if a["n"] >= minimo or
            (solo is not None and a["c"] in CORTOS and a["p"] >= solo)]


def coincideHuella(a, hora, ref):
    # igual que la web: compara el audio desde 4 s antes hasta 5 s despues con la plantilla
    y = leerAudio(hora, max(0, a["ini"] - 4), a["fin"] + 5)
    H = huella(y)
    return any(similitud(H, r).max() >= UMBRAL_HUELLA for r in ref[a["c"]])


def evaluarRegla(nombre, probs, clases, reales, palabras, ref):
    paso, minimo, solo, conHuella = REGLAS[nombre]
    fases = [0, 1] if paso == 1.0 else [0]     # sin traslape pruebo los dos puntos de corte
    total, ok, contadas, falsas = (collections.Counter() for _ in range(4))
    detalle = []
    for fase in fases:
        for hora, prob in probs.items():
            apar = detectar(prob, clases, paso, minimo, solo, fase)
            if conHuella:      # en estos slogans basta 1 bloque, pero tiene que coincidir la huella
                apar = [a for a in apar if a["c"] not in conHuella]
                apar += [a for a in detectar(prob, clases, paso, 1, None, fase)
                         if a["c"] in conHuella and coincideHuella(a, hora, ref)]
            for s, lista in reales.items():
                for h, a, b, _ in lista:
                    if h == hora:
                        total[s] += 1
                        ok[s] += any(x["c"] == s and x["ini"] <= b + 1 and x["fin"] + 1 >= a - 1 for x in apar)
            for x in apar:
                s = x["c"]
                contadas[s] += 1
                if any(h == hora and x["ini"] <= b + 2 and x["fin"] + 1 >= a - 2 for h, a, b, _ in reales[s]):
                    continue
                texto = normalizarTexto(" ".join(p for t, p in palabras[hora]
                                                 if x["ini"] - 4 <= t <= x["fin"] + 4))
                if not any(f in texto for f in FRASE[s]):
                    falsas[s] += 1
                    detalle.append([s, hora, x["ini"], x["fin"], x["n"], round(x["p"], 3), texto])
    n = len(fases)
    filas = [{"regla": nombre, "slogan": s, "reales": total[s] // n, "detectadas_pct": round(100 * ok[s] / total[s]),
              "contadas": round(contadas[s] / n), "falsas": round(falsas[s] / n)} for s in reales]
    horas = sum(len(p) for p in probs.values()) * SALTO / 3600
    filas.append({"regla": nombre, "slogan": "TOTAL", "reales": sum(total.values()) // n,
                  "detectadas_pct": round(100 * sum(ok.values()) / sum(total.values())),
                  "contadas": round(sum(contadas.values()) / n), "falsas": round(sum(falsas.values()) / n),
                  "falsas_por_hora": round(sum(falsas.values()) / n / horas, 1)})
    return filas, detalle


def medirRPPconTexto(probs, clases, palabras, ref):
    # la huella de referencia no sirve para saber cuantas veces salio RPP (hay varias grabaciones),
    # asi que aqui la verdad es la transcripcion: cada vez que dice "confianza y credibilidad"
    veces = []
    for hora, lista in palabras.items():
        w = [(t, normalizarTexto(p)) for t, p in lista]
        veces += [(hora, w[k][0]) for k in range(len(w) - 2)
                  if [w[k][1], w[k + 1][1], w[k + 2][1]] == ["confianza", "y", "credibilidad"]]
    filas = []
    for nombre, refs in (("una grabacion", ref["RPP"][:1]), ("varias grabaciones", ref["RPP"])):
        ok = 0
        for fase in (0, 1):
            apar = {}
            for hora, ini in veces:
                if hora not in apar:
                    apar[hora] = [a for a in detectar(probs[hora], clases, 1.0, 1, None, fase)
                                  if a["c"] == "RPP" and coincideHuella(a, hora, {"RPP": refs})]
                ok += any(a["ini"] <= ini + 6 and a["fin"] + 1 >= ini - 1 for a in apar[hora])
        filas.append({"referencia": nombre, "grabaciones": len(refs), "veces_texto": len(veces),
                      "detectadas_pct": round(100 * ok / (2 * len(veces)))})
    pd.DataFrame(filas).to_csv(os.path.join(CARPETA_RES, "p13_rpp_texto.csv"), index=False)
    print(pd.DataFrame(filas).to_string(index=False))


def mainProcess():
    clases, probs = probabilidades()
    reales = aparicionesReales()
    palabras = collections.defaultdict(list)
    for hora, ini, _, p in leerPalabras():
        palabras[hora].append((float(ini), p))
    ref = plantillasSlogans()
    filas = []
    for nombre in REGLAS:
        f, detalle = evaluarRegla(nombre, probs, clases, reales, palabras, ref)
        filas += f
        if nombre == "actual":
            pd.DataFrame(detalle, columns=["slogan", "hora", "inicio_s", "fin_s", "bloques", "prob_max", "texto"]) \
              .to_csv(os.path.join(CARPETA_RES, "p13_falsas.csv"), index=False)
    medirRPPconTexto(probs, clases, palabras, ref)
    r = pd.DataFrame(filas)
    r.to_csv(os.path.join(CARPETA_RES, "p13_evaluacion.csv"), index=False)
    print("horas evaluadas:", round(sum(len(p) for p in probs.values()) * SALTO / 3600, 2))
    print(r.fillna("").to_string(index=False))


if __name__ == "__main__":
    mainProcess()
