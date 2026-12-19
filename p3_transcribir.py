# p3_transcribir.py
# Paso 3: saco el texto de cada hora de audio con Whisper (faster-whisper, modelo small)
# El texto me sirve para:
#   - encontrar donde aparecen las marcas (Mi Banco, etc.)
#   - poner el "texto asociado" de cada segmento que pide el examen
# Guardo frases y palabras con su tiempo de inicio y fin.

import csv
import glob
import os
import site
import sys
import time

import soundfile as sf

BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_WAV = os.path.join(BASE, "wav")
CARPETA_TXT = os.path.join(BASE, "transcripcion")
MODELO = "small"


def prepararGPU():
    # las dll de CUDA (cublas, cudnn) se instalaron con pip, aviso donde estan
    for p in glob.glob(os.path.join(site.getusersitepackages(), "nvidia", "*", "bin")):
        os.add_dll_directory(p)
        os.environ["PATH"] = p + ";" + os.environ["PATH"]


def cargarModelo():
    from faster_whisper import WhisperModel
    try:
        prepararGPU()
        return WhisperModel(MODELO, device="cuda", compute_type="float16")
    except Exception as e:
        print("sin GPU, uso CPU:", e)
        return WhisperModel(MODELO, device="cpu", compute_type="int8")


class Palabra:
    def __init__(self, start, end, word, probability):
        self.start, self.end, self.word, self.probability = start, end, word, probability


class Frase:
    def __init__(self, start, end, text, words):
        self.start, self.end, self.text, self.words = start, end, text, words


def transcribirPorTrozos(modelo, audio, trozo_s=300):
    # transcribo en trozos de 5 minutos y sumo el desfase de cada trozo.
    # Si en un trozo falla la alineacion de palabras (error conocido de faster-whisper
    # con fragmentos muy cortos), repito ese trozo sin tiempos por palabra y reparto
    # las palabras de forma pareja dentro de la frase.
    salida = []
    paso = trozo_s * 16000
    for ini in range(0, len(audio), paso):
        pedazo = audio[ini:ini + paso]
        off = ini / 16000
        try:
            segs = list(modelo.transcribe(pedazo, language="es", word_timestamps=True,
                                          condition_on_previous_text=False)[0])
            for s in segs:
                ws = [Palabra(w.start + off, w.end + off, w.word, w.probability) for w in (s.words or [])]
                salida.append(Frase(s.start + off, s.end + off, s.text, ws))
        except Exception as e:
            print(f"  trozo {off:.0f}s: sin tiempos por palabra ({type(e).__name__})")
            segs = list(modelo.transcribe(pedazo, language="es", word_timestamps=False,
                                          condition_on_previous_text=False)[0])
            for s in segs:
                tokens = s.text.split()
                d = (s.end - s.start) / max(1, len(tokens))
                ws = [Palabra(s.start + off + i * d, s.start + off + (i + 1) * d, t, 0.0)
                      for i, t in enumerate(tokens)]
                salida.append(Frase(s.start + off, s.end + off, s.text, ws))
    return salida


def transcribirArchivo(modelo, ruta_wav):
    nombre = os.path.basename(ruta_wav).replace(".wav", "")
    salida_frases = os.path.join(CARPETA_TXT, nombre + "_frases.csv")
    salida_palabras = os.path.join(CARPETA_TXT, nombre + "_palabras.csv")
    if os.path.exists(salida_palabras):
        print("ya existe", nombre)
        return
    t0 = time.time()
    # leo el wav yo mismo (ya esta en 16 kHz mono), asi no dependo de PyAV
    audio, _ = sf.read(ruta_wav, dtype="float32")
    segmentos = transcribirPorTrozos(modelo, audio)
    with open(salida_frases + ".tmp", "w", newline="", encoding="utf-8") as ff, \
         open(salida_palabras + ".tmp", "w", newline="", encoding="utf-8") as fp:
        wf = csv.writer(ff)
        wp = csv.writer(fp)
        wf.writerow(["archivo", "inicio", "fin", "texto"])
        wp.writerow(["archivo", "inicio", "fin", "palabra", "prob"])
        for s in segmentos:
            wf.writerow([nombre, round(s.start, 2), round(s.end, 2), s.text.strip()])
            for w in (s.words or []):
                wp.writerow([nombre, round(w.start, 2), round(w.end, 2),
                             w.word.strip(), round(w.probability, 3)])
    os.replace(salida_frases + ".tmp", salida_frases)
    os.replace(salida_palabras + ".tmp", salida_palabras)
    print(f"{nombre}: {time.time()-t0:.0f} s")


def mainProcess():
    os.makedirs(CARPETA_TXT, exist_ok=True)
    modelo = cargarModelo()
    for ruta in sorted(glob.glob(os.path.join(CARPETA_WAV, "*.wav"))):
        transcribirArchivo(modelo, ruta)


if __name__ == "__main__":
    mainProcess()
