# p2_convertir.py
# Paso 2: paso cada archivo .aac grabado a .wav (16 kHz, mono)
# Lo hago porque librosa y Whisper trabajan mejor con WAV.
# 16 kHz alcanza para la voz y la musica de los slogans
# (la voz llega hasta unos 8 kHz) y pesa 8 veces menos que 44.1 kHz estereo.

import os
import subprocess
import sys
import time

import imageio_ffmpeg

BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_AAC = os.path.join(BASE, "audio")
CARPETA_WAV = os.path.join(BASE, "wav")
SR = 16000


def convertirArchivo(ruta_aac, ruta_wav):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    comando = [ffmpeg, "-y", "-loglevel", "error",
               "-i", ruta_aac,
               "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16",
               ruta_wav]
    # el ultimo frame del aac puede venir cortado, ffmpeg avisa pero igual convierte
    subprocess.run(comando, check=False)


def mainProcess(solo_cerrados=True):
    os.makedirs(CARPETA_WAV, exist_ok=True)
    archivos = sorted(f for f in os.listdir(CARPETA_AAC) if f.endswith(".aac"))
    if solo_cerrados:
        # el archivo mas nuevo puede estar grabandose, no lo toco
        ahora = time.time()
        archivos = [f for f in archivos
                    if ahora - os.path.getmtime(os.path.join(CARPETA_AAC, f)) > 120]
    for f in archivos:
        destino = os.path.join(CARPETA_WAV, f.replace(".aac", ".wav"))
        if os.path.exists(destino):
            print("ya existe", destino)
            continue
        t0 = time.time()
        convertirArchivo(os.path.join(CARPETA_AAC, f), destino)
        print(f"{f} -> wav  ({os.path.getsize(destino)/1e6:.1f} MB, {time.time()-t0:.1f} s)")


if __name__ == "__main__":
    mainProcess(solo_cerrados=(len(sys.argv) < 2 or sys.argv[1] != "todos"))
