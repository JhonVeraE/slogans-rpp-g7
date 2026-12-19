# comun.py
# Funciones que uso en varios pasos (rutas, lectura de audio, huella de audio)

import glob
import os
import re
import unicodedata

import librosa
import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_WAV = os.path.join(BASE, "wav")
CARPETA_TXT = os.path.join(BASE, "transcripcion")
SR = 16000
HOP = 800            # 800 muestras = 0.05 s, o sea 20 cuadros por segundo
N_MELS = 40


def listaHoras():
    return sorted(glob.glob(os.path.join(CARPETA_WAV, "rpp_*.wav")))


def nombreHora(ruta):
    return os.path.basename(ruta).replace(".wav", "")


def leerAudio(nombre, inicio=0.0, fin=None):
    ruta = os.path.join(CARPETA_WAV, nombre + ".wav")
    a = int(inicio * SR)
    b = None if fin is None else int(fin * SR)
    y, _ = sf.read(ruta, start=a, stop=b, dtype="float32")
    return y


def huella(y):
    # "huella" del audio: espectrograma mel en dB, 20 cuadros por segundo
    # la uso para buscar el mismo anuncio repetido en todo el dia
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=HOP,
                                       n_mels=N_MELS, fmin=60, fmax=7600)
    m = librosa.power_to_db(m, ref=1.0)
    # resto la media de cada cuadro para que no importe el volumen
    m = m - m.mean(axis=0, keepdims=True)
    return m.astype(np.float32)


def normalizarTexto(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()
