# p11_figuras_informe.py
# Paso 11: tablas y figuras de evidencia para el informe
#   A) cuadro de slogans: descripcion y hora real H:M:S:ms de inicio y fin de un ejemplo
#   B) cuadro de 10 muestras por slogan: nombre del archivo, espectrograma y texto
#   C) histogramas de las variables mas significativas, por slogan (slogan vs OTROS)
#   D) ejemplo numerico de los atributos de un segmento de cada slogan

import collections
import datetime
import json
import os
import textwrap

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import BASE, SR, leerAudio
from p5_segmentar import leerPalabras, textoDeBloque
from p7_atributos import SLOGANS_FINALES

CARPETA_FIG = os.path.join(BASE, "figuras")
CARPETA_RES = os.path.join(BASE, "resultados")
FRASES = {"RPP": "RPP, confianza y credibilidad por todos los medios",
          "MINSA_DENGUE": "MINSA: una atencion a tiempo puede salvar tu vida",
          "INCA_KOLA": "Inca Kola: cuando nos unimos, el Peru sabe mas rico",
          "PLUS_ENERGIA": "Plus Energia: la energia que impulsa el desarrollo sostenible del Peru",
          "CAJA_AREQUIPA": "Caja Arequipa: saca tu credito hoy",
          "CAJA_ICA": "Caja Ica te acompana al ritmo de tu progreso",
          "CARITAS": "Caritas: mira con el corazon",
          "INNOVA_SCHOOLS": "Innova Schools: preparados para destacar en la vida real",
          "HEYFIT": "Heyfit, la evolucion de las gaseosas",
          "MIBANCO": "Mibanco, con el respaldo de Credicorp"}


def horaReal(hora, segundos):
    t0 = datetime.datetime.strptime(hora.replace("rpp_", ""), "%Y%m%d_%H%M%S")
    t = t0 + datetime.timedelta(seconds=segundos)
    return t.strftime("%H:%M:%S:") + f"{t.microsecond // 1000:03d}"


def leerConsenso():
    with open(os.path.join(CARPETA_RES, "consenso_fragmentos.json"), encoding="utf-8") as f:
        return json.load(f)


def emisionesPorSlogan(final):
    em = collections.defaultdict(list)
    for fid, x in sorted(final.items()):
        if x["etiqueta"] in SLOGANS_FINALES and x["zona"]:
            em[x["etiqueta"]].append((fid, x))
    return em


def cuadroSlogans(em, final):
    filas = []
    for s in SLOGANS_FINALES:
        fid, x = em[s][0]
        a, b = x["zona"]
        filas.append({"slogan": s, "descripcion": FRASES[s], "archivo": x["hora"], "fragmento": fid,
                      "inicio": horaReal(x["hora"], a), "termino": horaReal(x["hora"], b),
                      "apariciones_etiquetadas": len(em[s])})
    otro = next((fid, x) for fid, x in sorted(final.items()) if x["etiqueta"] == "OTROS")
    filas.append({"slogan": "OTROS", "descripcion": "noticias, musica, voz del locutor u otros anuncios",
                  "archivo": otro[1]["hora"], "fragmento": otro[0],
                  "inicio": horaReal(otro[1]["hora"], otro[1]["ini"]),
                  "termino": horaReal(otro[1]["hora"], otro[1]["fin"]),
                  "apariciones_etiquetadas": sum(x["etiqueta"] == "OTROS" for x in final.values())})
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(CARPETA_RES, "p11_cuadro_slogans.csv"), index=False)
    print(df.to_string(index=False))
    return df


def cuadroMuestras(em, segs):
    filas = []
    cache_palabras = {}
    for s in SLOGANS_FINALES:
        # solo emisiones que tienen al menos un bloque de 1 s renombrado con el slogan
        con_archivo = set(segs[segs.etiqueta == s].fragmento)
        lista = [(fid, x) for fid, x in em[s] if fid in con_archivo][:10]
        fig, ejes = plt.subplots(2, 5, figsize=(15, 6.4))
        for j, (fid, x) in enumerate(lista):
            a, b = x["zona"]
            y = leerAudio(x["hora"], a, b)
            if x["hora"] not in cache_palabras:
                cache_palabras[x["hora"]] = leerPalabras(x["hora"])
            texto = textoDeBloque(cache_palabras[x["hora"]], a - 0.3, b + 0.3)
            archivos = segs[(segs.fragmento == fid) & (segs.etiqueta == s)].archivo.tolist()
            archivo = archivos[0] if archivos else "-"
            filas.append({"slogan": s, "muestra": j + 1, "archivo": archivo,
                          "inicio": horaReal(x["hora"], a), "texto": texto})
            ax = ejes[j // 5, j % 5]
            S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64), ref=np.max)
            librosa.display.specshow(S, sr=SR, ax=ax, cmap="magma", x_axis="time")
            ax.set_xlabel("")
            nombre = archivo.replace(s + "__", "").replace(".wav", "")
            ax.set_title(f"M{j + 1}: {s}__\n{nombre}\n" + "\n".join(textwrap.wrap(texto, 34)[:3]), fontsize=7)
        for j in range(len(lista), 10):
            ejes[j // 5, j % 5].axis("off")
        fig.suptitle(f"{s}: {len(lista)} muestras (nombre del archivo, espectrograma mel y texto de Whisper)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(CARPETA_FIG, f"p11_muestras_{s}.png"), dpi=110)
        plt.close(fig)
    pd.DataFrame(filas).to_csv(os.path.join(CARPETA_RES, "p11_cuadro_muestras.csv"), index=False)
    print("cuadro de muestras listo:", len(filas), "muestras")


def histogramasPorSlogan(df, ranking, n_atr=2):
    atr = ranking.atributo.tolist()[:n_atr]
    fig, ejes = plt.subplots(5, 4, figsize=(13, 13))
    otros = df[df.etiqueta == "OTROS"]
    for i, s in enumerate(SLOGANS_FINALES):
        d = df[df.etiqueta == s]
        for j, a in enumerate(atr):
            ax = ejes[i // 2, (i % 2) * 2 + j]
            lo, hi = np.percentile(df[a], [1, 99])
            bins = np.linspace(lo, hi, 30)
            ax.hist(otros[a], bins=bins, density=True, alpha=0.45, color="#9aa5a2", label="OTROS")
            ax.hist(d[a], bins=bins, density=True, alpha=0.75, color="#0f6e5a", label=s)
            ax.set_title(f"{s} - {a}", fontsize=8)
            ax.tick_params(labelsize=6)
            if i == 0 and j == 0:
                ax.legend(fontsize=6)
    fig.suptitle("Histogramas de las 2 variables mas significativas: cada slogan (verde) frente a OTROS (gris)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, "p11_histogramas_por_slogan.png"), dpi=120)
    plt.close(fig)
    print("histogramas por slogan:", atr)


def ejemploAtributos(df):
    cols = ["t_rms", "t_zcr_media", "t_curtosis", "t_entropia_energia", "f_centroide", "f_rolloff85",
            "f_planitud", "f_dominante", "f_entropia", "mfcc1_media", "mfcc2_media"]
    ej = df.groupby("etiqueta").head(1).set_index("etiqueta")[cols]
    ej = ej.loc[[c for c in SLOGANS_FINALES + ["OTROS"] if c in ej.index]]
    ej.round(4).to_csv(os.path.join(CARPETA_RES, "p11_ejemplo_atributos.csv"))
    print(ej.round(3).to_string())


def mainProcess():
    final = leerConsenso()
    em = emisionesPorSlogan(final)
    segs = pd.read_csv(os.path.join(BASE, "etiquetas_segmentos_k1.0.csv"))
    cuadroSlogans(em, final)
    cuadroMuestras(em, segs)
    df = pd.read_csv(os.path.join(BASE, "dataset_k1.0.csv"))
    ranking = pd.read_csv(os.path.join(CARPETA_RES, "p8_ranking_atributos.csv"))
    histogramasPorSlogan(df, ranking)
    ejemploAtributos(df)


if __name__ == "__main__":
    mainProcess()
