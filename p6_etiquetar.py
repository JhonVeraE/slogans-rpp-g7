# p6_etiquetar.py
# Paso 6: uso las etiquetas que el grupo puso A MANO en la pagina de etiquetado
#   - cada persona escucho fragmentos de 8 s, eligio el slogan (u OTROS) y marco con I / F
#     donde empieza y termina el slogan dentro del fragmento
#   - exporto todo con:  python p4d_cargar_supabase.py exportar <codigo>  -> etiquetas_grupo.json
#   A) kappa: comparo los fragmentos que escucharon dos personas (kappa de Cohen)
#   B) etiqueta final de cada fragmento (consenso) y su zona de slogan en segundos de la hora
#   C) cada segmento de k segundos que cae dentro de un fragmento etiquetado toma la etiqueta
#      del slogan con el que mas se cruza (si cubre al menos la mitad del bloque); si no, OTROS
#      y lo copio como ETIQUETA__archivo.wav (lo pide el examen)

import collections
import csv
import glob
import itertools
import json
import os
import shutil
import sys

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from comun import BASE

RUTA_JSON = os.path.join(BASE, "etiquetas_grupo.json")
CARPETA_SEG = os.path.join(BASE, "segmentos")
CARPETA_SALIDA = os.path.join(BASE, "segmentos_etiquetados")


def persona(nombre):
    # una persona escribio su nombre de dos formas, las junto
    return "Jhon Vera Estela" if "vera estela" in nombre.lower() else nombre.strip()


def claseBase(etq):
    # RPP_V2 es otra version del mismo slogan: para la clase uso el nombre base
    return etq.replace("_V2", "")


def leerEtiquetas():
    with open(RUTA_JSON, encoding="utf-8") as f:
        datos = json.load(f)
    for e in datos:
        e["persona"] = persona(e["nombre"])
        e["clase"] = claseBase(e["etiqueta"])
    return datos


def kappaGrupo(datos, quitar_no_seguro=False):
    por_frag = collections.defaultdict(list)
    for e in datos:
        if quitar_no_seguro and e["clase"] == "NO_SEGURO":
            continue
        por_frag[e["fragmento_id"]].append(e)
    a, b, pares = [], [], collections.defaultdict(lambda: ([], []))
    for fid, L in por_frag.items():
        for x, y in itertools.combinations(L, 2):
            a.append(x["clase"])
            b.append(y["clase"])
            clave = tuple(sorted([x["persona"], y["persona"]]))
            p = pares[clave]
            (p[0] if clave[0] == x["persona"] else p[1]).append(x["clase"])
            (p[1] if clave[0] == x["persona"] else p[0]).append(y["clase"])
    acuerdo = np.mean(np.array(a) == np.array(b))
    kappa = cohen_kappa_score(a, b)
    titulo = "sin NO_SEGURO" if quitar_no_seguro else "todas las etiquetas"
    print(f"\n== kappa ({titulo}) ==")
    print(f"{len(a)} pares de etiquetas   acuerdo simple = {acuerdo:.3f}   kappa de Cohen = {kappa:.3f}")
    for clave, (u, v) in sorted(pares.items()):
        if len(u) >= 5:
            k = cohen_kappa_score(u, v) if len(set(u) | set(v)) > 1 else 1.0
            print(f"   {clave[0][:18]:18s} vs {clave[1][:18]:18s} n={len(u):3d} acuerdo={np.mean(np.array(u) == np.array(v)):.2f} kappa={k:.2f}")
    clases = sorted(set(a) | set(b))
    matriz = confusion_matrix(a + b, b + a, labels=clases)   # simetrica: no importa quien es "1" o "2"
    return kappa, acuerdo, clases, matriz, len(a)


def consenso(datos, fragmentos):
    # etiqueta final de cada fragmento:
    #   1) la que mas se repite sin contar NO_SEGURO
    #   2) si hay empate entre dos slogans, gana el que coincide con la huella de audio
    #   3) si solo hay NO_SEGURO, el fragmento no se usa
    por_frag = collections.defaultdict(list)
    for e in datos:
        por_frag[e["fragmento_id"]].append(e)
    final = {}
    for fid, L in por_frag.items():
        votos = collections.Counter(e["clase"] for e in L if e["clase"] != "NO_SEGURO")
        if not votos:
            continue
        top = votos.most_common()
        empatados = [c for c, n in top if n == top[0][1]]
        f = fragmentos[fid]
        if len(empatados) > 1:
            etq = f["sugerido"] if f["sugerido"] in empatados else sorted(empatados)[0]
        else:
            etq = empatados[0]
        zona = None
        if etq != "OTROS":
            ini = [e["slogan_ini"] for e in L if e["clase"] == etq and e["slogan_ini"] is not None]
            fin = [e["slogan_fin"] for e in L if e["clase"] == etq and e["slogan_fin"] is not None]
            if ini and fin:
                zona = (f["ini"] + float(np.median(ini)), f["ini"] + float(np.median(fin)))
            else:
                zona = (f["ini"], f["fin"])     # sin marcas: tomo todo el fragmento
        final[fid] = {"hora": f["hora"], "ini": f["ini"], "fin": f["fin"], "etiqueta": etq, "zona": zona}
    return final


def leerFragmentos():
    frag = {}
    for ruta in glob.glob(os.path.join(BASE, "etiquetado_web", "fragmentos_*.json")):
        with open(ruta, encoding="utf-8") as f:
            for x in json.load(f):
                frag[x["id"]] = x
    return frag


def etiquetaDeBloque(final_hora, a, b):
    # devuelve (etiqueta, id del fragmento) o None si el bloque no cae dentro de un fragmento etiquetado
    k = b - a
    for fid, x in final_hora:
        if a >= x["ini"] - 1e-6 and b <= x["fin"] + 1e-6:
            if x["zona"] is None:
                return "OTROS", fid
            cruce = min(b, x["zona"][1]) - max(a, x["zona"][0])
            return (x["etiqueta"] if cruce >= 0.5 * k else "OTROS"), fid
    return None


def etiquetarSegmentos(k, final):
    carpeta = os.path.join(CARPETA_SEG, f"k{k}")
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    por_hora = collections.defaultdict(list)
    for fid, x in final.items():
        por_hora[x["hora"]].append((fid, x))
    filas = []
    for hora, lista in sorted(por_hora.items()):
        for ruta_seg in sorted(glob.glob(os.path.join(carpeta, hora + "_*.wav"))):
            nombre = os.path.basename(ruta_seg)
            t0 = float(nombre.rsplit("_", 1)[1].replace(".wav", ""))
            r = etiquetaDeBloque(lista, t0, t0 + k)
            if r is None:
                continue
            etq, fid = r
            # grupo = emision del anuncio; sirve para que una misma emision no quede en train y test
            grupo = f"{hora}|{int(final[fid]['zona'][0]) if final[fid]['zona'] else fid}"
            nuevo = f"{etq}__{nombre}"
            shutil.copy2(ruta_seg, os.path.join(CARPETA_SALIDA, nuevo))
            filas.append([nuevo, hora, t0, etq, grupo, fid])
    with open(os.path.join(BASE, f"etiquetas_segmentos_k{k}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "hora", "inicio", "etiqueta", "grupo", "fragmento"])
        w.writerows(filas)
    conteo = collections.Counter(r[3] for r in filas)
    print(f"\n== segmentos de {k} s etiquetados ==")
    for etq, n in conteo.most_common():
        print(f"{etq:25s} {n}")
    return filas


def guardarKappa(res, ruta):
    kappa, acuerdo, clases, matriz, n = res
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + clases)
        for c, fila in zip(clases, matriz):
            w.writerow([c] + list(fila))


def mainProcess(argv):
    datos = leerEtiquetas()
    print(len(datos), "etiquetas de", len({e["persona"] for e in datos}), "personas")
    print(collections.Counter(e["persona"] for e in datos))
    os.makedirs(os.path.join(BASE, "resultados"), exist_ok=True)
    guardarKappa(kappaGrupo(datos), os.path.join(BASE, "resultados", "kappa_matriz_todas.csv"))
    guardarKappa(kappaGrupo(datos, quitar_no_seguro=True), os.path.join(BASE, "resultados", "kappa_matriz_sin_no_seguro.csv"))
    final = consenso(datos, leerFragmentos())
    print("\n== etiqueta final por fragmento ==")
    print(collections.Counter(x["etiqueta"] for x in final.values()).most_common())
    with open(os.path.join(BASE, "resultados", "consenso_fragmentos.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=1)
    if len(argv) >= 2:
        etiquetarSegmentos(float(argv[1]), final)


if __name__ == "__main__":
    mainProcess(sys.argv)
