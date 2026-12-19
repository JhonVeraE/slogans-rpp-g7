# p4_candidatos.py
# Paso 4: busco candidatos a slogan
#   A) por texto: frases que se repiten muchas veces en el dia (los anuncios se repiten igualitos)
#   B) por audio: tomo un pedazo de un slogan y lo busco en todas las horas
#      comparando la "huella" (espectrograma mel). Asi cuento cuantas veces salio.
# Esto NO reemplaza el etiquetado manual: solo me dice donde ir a escuchar en Audacity.

import collections
import csv
import glob
import os
import sys

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from comun import (BASE, CARPETA_TXT, HOP, SR, huella, leerAudio, listaHoras,
                   nombreHora, normalizarTexto)

CARPETA_CACHE = os.path.join(BASE, "cache")
CARPETA_CAND = os.path.join(BASE, "candidatos")
FPS = SR / HOP     # cuadros por segundo de la huella (20)


# ---------------- A) por texto ----------------
def leerFrases():
    filas = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA_TXT, "*_frases.csv"))):
        with open(ruta, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r["inicio"] = float(r["inicio"])
                r["fin"] = float(r["fin"])
                r["norm"] = normalizarTexto(r["texto"])
                filas.append(r)
    return filas


def frasesRepetidas(filas, min_palabras=3, min_veces=5):
    conteo = collections.defaultdict(list)
    for r in filas:
        if len(r["norm"].split()) >= min_palabras:
            conteo[r["norm"]].append(r)
    rep = [(k, v) for k, v in conteo.items() if len(v) >= min_veces]
    rep.sort(key=lambda kv: -len(kv[1]))
    return rep


def guardarRepetidas(rep):
    ruta = os.path.join(CARPETA_CAND, "frases_repetidas.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["veces", "frase", "primera_hora", "primer_inicio", "primer_fin", "duracion_media"])
        for k, v in rep:
            dur = np.mean([x["fin"] - x["inicio"] for x in v])
            w.writerow([len(v), v[0]["texto"], v[0]["archivo"], v[0]["inicio"],
                        v[0]["fin"], round(dur, 2)])
    print("guardado", ruta)


def leerPalabras():
    palabras = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA_TXT, "*_palabras.csv"))):
        with open(ruta, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = normalizarTexto(r["palabra"])
                if p:
                    palabras.append((r["archivo"], float(r["inicio"]), float(r["fin"]), p))
    return palabras


def ngramasRepetidos(palabras, n=5, min_veces=8, separacion=60):
    # Whisper corta las frases distinto cada vez, por eso cuento secuencias de n palabras
    # una aparicion nueva solo cuenta si esta a mas de 60 s de la anterior
    ocurr = collections.defaultdict(list)
    for i in range(len(palabras) - n + 1):
        bloque = palabras[i:i + n]
        if len({b[0] for b in bloque}) > 1:
            continue
        g = " ".join(b[3] for b in bloque)
        ocurr[g].append((bloque[0][0], bloque[0][1], bloque[-1][2]))
    res = []
    for g, v in ocurr.items():
        v.sort()
        dist = []
        for (a, t, f) in v:
            if not dist or dist[-1][0] != a or t - dist[-1][1] > separacion:
                dist.append((a, t, f))
        if len(dist) >= min_veces:
            res.append((len(dist), g, dist))
    res.sort(key=lambda x: -x[0])
    ruta = os.path.join(CARPETA_CAND, "secuencias_repetidas.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["veces", "secuencia", "apariciones"])
        for c, g, d in res:
            w.writerow([c, g, " | ".join(f"{a}@{t:.1f}" for a, t, _ in d)])
    return res


# ---------------- B) por audio ----------------
def huellaHora(ruta_wav):
    os.makedirs(CARPETA_CACHE, exist_ok=True)
    cache = os.path.join(CARPETA_CACHE, nombreHora(ruta_wav) + "_huella.npy")
    if os.path.exists(cache):
        return np.load(cache)
    import soundfile as sf
    y, _ = sf.read(ruta_wav, dtype="float32")
    h = huella(y)
    np.save(cache, h)
    return h


def similitud(H, T):
    # similitud coseno entre la plantilla T (bandas x L) y cada ventana de H
    L = T.shape[1]
    num = np.zeros(H.shape[1] - L + 1, dtype=np.float64)
    for b in range(H.shape[0]):
        num += fftconvolve(H[b], T[b][::-1], mode="valid")
    e = np.concatenate([[0.0], np.cumsum((H.astype(np.float64) ** 2).sum(axis=0))])
    energia = e[L:] - e[:-L]
    # si la ventana es casi silencio digital la similitud no tiene sentido, la pongo en 0
    piso = 1.0 * L * H.shape[0]
    s = num / (np.sqrt(np.maximum(energia, piso)) * np.linalg.norm(T) + 1e-9)
    s[energia < piso] = 0.0
    return s


def buscarPlantilla(hora, inicio, fin, umbral=0.85):
    # umbral 0.85: en la prueba con Mi Banco las repeticiones reales dieron > 0.94
    # y el resto de la radio quedo por debajo de 0.78
    y = leerAudio(hora, inicio, fin)
    T = huella(y)
    L = T.shape[1]
    hallazgos = []
    for ruta in listaHoras():
        H = huellaHora(ruta)
        s = similitud(H, T)
        picos, prop = find_peaks(s, height=umbral, distance=L)
        for p, v in zip(picos, prop["peak_heights"]):
            hallazgos.append((nombreHora(ruta), round(p / FPS, 2),
                              round(p / FPS + (fin - inicio), 2), round(float(v), 3)))
    return hallazgos


def sugerirEtiquetas(ruta_slogans):
    # slogans.csv tiene una muestra de referencia de cada slogan: nombre,hora,inicio,fin
    # busco cada uno en las 12 horas y escribo archivos de etiquetas de Audacity
    # en etiquetas_sugeridas/ (son SOLO sugerencias: el etiquetado lo reviso a mano)
    carpeta = os.path.join(BASE, "etiquetas_sugeridas")
    os.makedirs(carpeta, exist_ok=True)
    por_hora = collections.defaultdict(list)
    resumen = []
    with open(ruta_slogans, encoding="utf-8") as f:
        for s in csv.DictReader(f):
            res = buscarPlantilla(s["hora"], float(s["inicio"]), float(s["fin"]))
            resumen.append((s["nombre"], len(res)))
            print(f"{s['nombre']:20s} {len(res):3d} apariciones")
            for (hora, a, b, sim) in res:
                por_hora[hora].append((a, b, f"{s['nombre']}?{sim:.2f}"))
    for ruta in listaHoras():
        hora = nombreHora(ruta)
        with open(os.path.join(carpeta, hora + ".txt"), "w", encoding="utf-8") as f:
            for (a, b, e) in sorted(por_hora[hora]):
                f.write(f"{a:.3f}\t{b:.3f}\t{e}\n")
    with open(os.path.join(CARPETA_CAND, "conteo_slogans.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slogan", "apariciones_12h"])
        w.writerows(resumen)
    return resumen


def mainProcess(argv):
    os.makedirs(CARPETA_CAND, exist_ok=True)
    if len(argv) == 3 and argv[1] == "sugerir":
        return sugerirEtiquetas(argv[2])
    if len(argv) >= 4:
        # uso: python p4_candidatos.py <hora> <inicio_s> <fin_s> [nombre]
        hora, ini, fin = argv[1], float(argv[2]), float(argv[3])
        etiqueta = argv[4] if len(argv) > 4 else "slogan"
        res = buscarPlantilla(hora, ini, fin)
        ruta = os.path.join(CARPETA_CAND, f"repeticiones_{etiqueta}.csv")
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["archivo", "inicio", "fin", "similitud"])
            w.writerows(res)
        print(f"{etiqueta}: {len(res)} apariciones -> {ruta}")
        return res
    filas = leerFrases()
    rep = frasesRepetidas(filas)
    guardarRepetidas(rep)
    for k, v in rep[:40]:
        print(f"{len(v):3d}  {v[0]['texto'][:90]}")
    res = ngramasRepetidos(leerPalabras())
    vistos = []
    for c, g, _ in res:
        if any(len(set(g.split()) & set(v.split())) >= 3 for v in vistos):
            continue
        vistos.append(g)
        print(f"{c:3d}  {g}")
        if len(vistos) >= 70:
            break


if __name__ == "__main__":
    mainProcess(sys.argv)
