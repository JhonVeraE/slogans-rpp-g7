# p10b_exportar_web.py
# Paso 10b: paso el modelo entrenado a la pagina que corre EN EL NAVEGADOR
#   - modelo.json: orden de los atributos, media y escala del StandardScaler, pesos de la red,
#     clases y los filtros mel y chroma de librosa (asi JavaScript calcula lo mismo que Python)
#   - prueba_atributos.json: unos bloques de audio con sus atributos calculados en Python,
#     para comprobar que atributos.js da los mismos numeros

import csv
import json
import os

import joblib
import librosa
import numpy as np
import soundfile as sf

from comun import BASE, SR, huella, leerAudio
from p7_atributos import SLOGANS_FINALES, atributosSegmento

CARPETA = os.path.join(BASE, "web_navegador")


def exportarHuellas(nombres=SLOGANS_FINALES):
    # plantilla del anuncio real de cada slogan: la web confirma comparando el audio
    ref = {f["nombre"]: f for f in csv.DictReader(open(os.path.join(BASE, "slogans.csv"), encoding="utf-8"))}
    plantillas = {}
    for s in nombres:
        h = huella(leerAudio(ref[s]["hora"], float(ref[s]["inicio"]), float(ref[s]["fin"])))
        plantillas[s] = np.round(h.T, 4).tolist()          # [cuadro][banda]
    filtro = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=40, fmin=60, fmax=7600)
    return {"filtro": np.round(filtro, 9).tolist(), "plantillas": plantillas}


def exportarModelo():
    m = joblib.load(os.path.join(BASE, "modelo", "modelo_slogans.joblib"))
    red = m["red"]
    datos = {
        "atributos": m["atributos"],
        "media": m["escala"].mean_.tolist(),
        "escala": m["escala"].scale_.tolist(),
        "clases": m["clases"],
        "huella": exportarHuellas(),
        "capas": [{"W": np.round(W, 7).tolist(), "b": np.round(b, 7).tolist()}
                  for W, b in zip(red.coefs_, red.intercepts_)],
        "filtros": {
            "mel": np.round(librosa.filters.mel(sr=SR, n_fft=512, n_mels=128), 9).tolist(),
            "chroma": np.round(librosa.filters.chroma(sr=SR, n_fft=2048, tuning=0.0, n_chroma=12), 9).tolist(),
        },
    }
    with open(os.path.join(CARPETA, "modelo.json"), "w", encoding="utf-8") as f:
        json.dump(datos, f, separators=(",", ":"))
    print("modelo.json:", os.path.getsize(os.path.join(CARPETA, "modelo.json")) // 1024, "KB")
    return m


def exportarPrueba(m, n=6):
    # bloques de slogans y de OTROS ya etiquetados
    import pandas as pd
    t = pd.read_csv(os.path.join(BASE, "etiquetas_segmentos_k1.0.csv"))
    elegidos = pd.concat([t[t.etiqueta == "RPP"].head(2), t[t.etiqueta == "INCA_KOLA"].head(2),
                          t[t.etiqueta == "OTROS"].head(n - 4)])
    casos = []
    for _, r in elegidos.iterrows():
        nombre = r.archivo.split("__", 1)[1]
        y, _ = sf.read(os.path.join(BASE, "segmentos", "k1.0", nombre), dtype="float32")
        d = atributosSegmento(y)
        x = np.array([[d[a] for a in m["atributos"]]])
        p = m["red"].predict_proba(m["escala"].transform(x))[0]
        casos.append({"archivo": r.archivo, "y": y.tolist(), "atributos": {k: float(v) for k, v in d.items()},
                      "prob": p.tolist()})
    with open(os.path.join(CARPETA, "prueba_atributos.json"), "w", encoding="utf-8") as f:
        json.dump(casos, f)
    print("prueba_atributos.json:", len(casos), "bloques")


def mainProcess():
    os.makedirs(CARPETA, exist_ok=True)
    m = exportarModelo()
    exportarPrueba(m)


if __name__ == "__main__":
    mainProcess()
