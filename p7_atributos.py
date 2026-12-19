# p7_atributos.py
# Paso 7: de cada segmento saco atributos numericos
#   - 20 estadisticas de la senal en el tiempo
#   - atributos de frecuencia con la FFT (centroide, ancho de banda, rolloff, planitud,
#     frecuencia dominante, entropia espectral y energia por bandas)
#   - 13 MFCC (media y desviacion) y 12 chroma (media)
# Las formulas estan en el informe; aqui esta como las calculo.

import csv
import os
import sys
import time

import librosa
import numpy as np
import pandas as pd
from scipy import stats

from comun import BASE, SR

SLOGANS_FINALES = ["RPP", "MINSA_DENGUE", "INCA_KOLA", "PLUS_ENERGIA", "CAJA_AREQUIPA",
                   "CAJA_ICA", "CARITAS", "INNOVA_SCHOOLS", "HEYFIT", "MIBANCO"]
BANDAS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]


def estadisticasTiempo(y):
    a = np.abs(y)
    rms = np.sqrt(np.mean(y ** 2))
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=512, hop_length=256)[0]
    # entropia de la energia: divido la senal en 20 pedazos y veo como se reparte la energia
    trozos = np.array_split(y ** 2, 20)
    p = np.array([t.sum() for t in trozos]) + 1e-12
    p = p / p.sum()
    q25, q50, q75 = np.percentile(y, [25, 50, 75])
    return {
        "t_media": y.mean(),
        "t_desv": y.std(),
        "t_var": y.var(),
        "t_min": y.min(),
        "t_max": y.max(),
        "t_rango": y.max() - y.min(),
        "t_rms": rms,
        "t_media_abs": a.mean(),
        "t_asimetria": stats.skew(y),
        "t_curtosis": stats.kurtosis(y),
        "t_q25": q25,
        "t_mediana": q50,
        "t_q75": q75,
        "t_iqr": q75 - q25,
        "t_factor_cresta": a.max() / (rms + 1e-12),
        "t_energia": np.sum(y ** 2),
        "t_entropia_energia": -np.sum(p * np.log2(p)),
        "t_zcr_media": zcr.mean(),
        "t_zcr_desv": zcr.std(),
        "t_silencio": np.mean(a < 0.01),
    }


def atributosFFT(y):
    N = len(y)
    X = np.abs(np.fft.rfft(y * np.hanning(N)))       # magnitud de la FFT
    f = np.fft.rfftfreq(N, 1 / SR)
    P = X ** 2
    Pn = P / (P.sum() + 1e-12)                        # espectro normalizado (suma 1)
    centroide = np.sum(f * Pn)
    ancho = np.sqrt(np.sum(((f - centroide) ** 2) * Pn))
    acum = np.cumsum(Pn)
    rolloff = f[np.searchsorted(acum, 0.85)]
    planitud = np.exp(np.mean(np.log(P + 1e-12))) / (np.mean(P) + 1e-12)
    d = {
        "f_centroide": centroide,
        "f_ancho_banda": ancho,
        "f_rolloff85": rolloff,
        "f_planitud": planitud,
        "f_dominante": f[np.argmax(P)],
        "f_entropia": -np.sum(Pn * np.log2(Pn + 1e-12)),
    }
    for (a, b) in BANDAS:
        d[f"f_banda_{a}_{b}"] = Pn[(f >= a) & (f < b)].sum()
    return d


def atributosMFCC(y):
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=512, hop_length=256)
    ch = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=2048, hop_length=512, tuning=0.0)   # afinacion fija: igual en la web
    d = {}
    for i in range(13):
        d[f"mfcc{i+1}_media"] = mf[i].mean()
        d[f"mfcc{i+1}_desv"] = mf[i].std()
    for i in range(12):
        d[f"chroma{i+1}"] = ch[i].mean()
    return d


def atributosSegmento(y):
    d = {}
    d.update(estadisticasTiempo(y))
    d.update(atributosFFT(y))
    d.update(atributosMFCC(y))
    return d


def construirDataset(k, max_otros_por_clase=20, semilla=7):
    import soundfile as sf
    tabla = pd.read_csv(os.path.join(BASE, f"etiquetas_segmentos_k{k}.csv"))
    # los 10 slogans que mas aparecieron (segun el etiquetado del grupo); los demas
    # anuncios (ASBANC, Head & Shoulders, Apuesta Total, InDrive) pasan a OTROS
    tabla["etiqueta"] = tabla.etiqueta.where(tabla.etiqueta.isin(SLOGANS_FINALES), "OTROS")
    slog = tabla[tabla.etiqueta != "OTROS"]
    otros_anuncio = tabla[(tabla.etiqueta == "OTROS") & ~tabla.archivo.str.startswith("OTROS__")]
    otros = tabla[tabla.archivo.str.startswith("OTROS__")]
    # OTROS es casi toda la radio: uso todos los bloques OTROS que el grupo escucho (son muy variados:
    # noticias, entrevistas, musica, humor) para que la red aprenda bien que NO es un slogan
    n_otros = min(len(otros), max_otros_por_clase * slog.etiqueta.value_counts().max())
    otros = otros.sample(n=n_otros, random_state=semilla)
    usar = pd.concat([slog, otros_anuncio, otros]).reset_index(drop=True)
    filas = []
    t0 = time.time()
    for _, r in usar.iterrows():
        nombre_original = r.archivo.split("__", 1)[1]
        y, _ = sf.read(os.path.join(BASE, "segmentos", f"k{k}", nombre_original), dtype="float32")
        d = {"archivo": r.archivo, "grupo": r.grupo}
        d.update(atributosSegmento(y))
        d["etiqueta"] = r.etiqueta
        filas.append(d)
    df = pd.DataFrame(filas)
    salida = os.path.join(BASE, f"dataset_k{k}.csv")
    df.to_csv(salida, index=False)
    print(f"{len(df)} filas x {df.shape[1] - 3} atributos en {time.time()-t0:.0f} s -> {salida}")
    return df


def mainProcess(argv):
    construirDataset(float(argv[1]))


if __name__ == "__main__":
    mainProcess(sys.argv)
