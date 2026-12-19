# p4c_fragmentos.py
# Paso 4c: preparo los fragmentos que el grupo va a etiquetar a mano en la pagina web
#   - CANDIDATO: donde la huella de audio se parece >= 0.85 a un slogan
#   - DUDOSO:    parecido entre 0.60 y 0.85 (otra version del slogan u otra cosa)
#   - AZAR:      8 s tomados al azar de la radio, lejos de los candidatos (ejemplos de OTROS
#                y control de slogans que la busqueda automatica no encontro)
# Cada fragmento trae 3 s de contexto antes y despues. Para cada uno guardo:
#   un mp3 chico, una imagen del espectrograma y el texto de Whisper.
# Tambien genero el SQL para cargar la lista de fragmentos en Supabase.
# El 20 % de los fragmentos lo deben etiquetar 2 personas (para el kappa).

import csv
import json
import os
import random
import subprocess
import sys

import imageio_ffmpeg
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

from comun import BASE, SR, huella, leerAudio, listaHoras, nombreHora
from p4_candidatos import FPS, huellaHora, leerPalabras, similitud

CONTEXTO = 3.0
UMBRAL_CAND = 0.85
UMBRAL_DUDA = 0.60
MAX_DUDOSOS_POR_SLOGAN = 8
N_AZAR = 150
PORC_DOBLE = 0.20
# cada dia de grabacion usa solo sus propias horas
FECHA_DIA = {"d1": "20261215", "d2": "20261216", "d1b": "20261215"}


def horasDelDia(dia):
    fecha = FECHA_DIA.get(dia, "")
    return [r for r in listaHoras() if "_" + fecha + "_" in os.path.basename(r)]


def buscarTodo(slogans, rutas):
    # devuelve (slogan, hora, inicio, fin, similitud) de todos los picos >= 0.60
    res = []
    huellas = {nombreHora(r): huellaHora(r) for r in rutas}
    for s in slogans:
        a, b = float(s["inicio"]), float(s["fin"])
        T = huella(leerAudio(s["hora"], a, b))
        L = T.shape[1]
        for hora, H in huellas.items():
            sim = similitud(H, T)
            picos, prop = find_peaks(sim, height=UMBRAL_DUDA, distance=L)
            for p, v in zip(picos, prop["peak_heights"]):
                res.append((s["nombre"], hora, p / FPS, p / FPS + (b - a), float(v)))
    return res


def quitarSolapes(lista):
    # si dos slogans marcan el mismo sitio me quedo con el de mayor similitud
    lista = sorted(lista, key=lambda x: -x[4])
    elegidos = []
    for x in lista:
        if all(not (x[1] == y[1] and x[2] < y[3] + 1 and y[2] < x[3] + 1) for y in elegidos):
            elegidos.append(x)
    return elegidos


def textoDe(palabras_por_hora, hora, a, b):
    return " ".join(p for (i, f, p) in palabras_por_hora.get(hora, []) if a <= (i + f) / 2 < b)


def guardarClip(hora, a, b, ruta_mp3, ruta_img, marca=None):
    y = leerAudio(hora, a, b)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                        "-i", "-", "-c:a", "libmp3lame", "-b:a", "48k", ruta_mp3],
                       input=y.astype(np.float32).tobytes())
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=160)), ref=np.max)
    fig = plt.figure(figsize=(7.2, 2.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
              extent=[0, len(y) / SR, 0, SR / 2])
    ax.axis("off")
    fig.savefig(ruta_img, format="jpg", pil_kwargs={"quality": 70})
    plt.close(fig)


def sqlTexto(t):
    return "'" + str(t).replace("'", "''") + "'"


def mainProcess(argv):
    dia = argv[1] if len(argv) > 1 else "d1"
    salida = argv[2] if len(argv) > 2 else os.path.join(BASE, "etiquetado_web")
    random.seed(2026 if dia == "d1" else 2027)
    carpeta = os.path.join(salida, "clips")
    os.makedirs(carpeta, exist_ok=True)
    slogans = list(csv.DictReader(open(os.path.join(BASE, "slogans.csv"), encoding="utf-8")))
    n_azar = N_AZAR
    if len(argv) > 3:
        # solo algunos slogans (los agregados despues): sin fragmentos al azar
        solo = argv[3].split(",")
        slogans = [s for s in slogans if s["nombre"] in solo]
        n_azar = 0
    rutas = horasDelDia(dia)
    print(f"{dia}: {len(rutas)} horas")
    picos = quitarSolapes(buscarTodo(slogans, rutas))
    cand = [x for x in picos if x[4] >= UMBRAL_CAND]
    dudas = []
    for s in slogans:
        d = sorted([x for x in picos if x[0] == s["nombre"] and x[4] < UMBRAL_CAND], key=lambda x: -x[4])
        dudas += d[:MAX_DUDOSOS_POR_SLOGAN]
    # azar: ventanas de 8 s lejos (> 10 s) de cualquier candidato o dudoso
    horas = [nombreHora(r) for r in rutas]
    ocupado = cand + dudas
    azar = []
    while len(azar) < n_azar:
        h = random.choice(horas)
        a = random.uniform(5, 3470 - 8)  # la hora extra dura ~58 min
        if all(not (x[1] == h and a < x[3] + 10 and x[2] < a + 8 + 10) for x in ocupado + azar):
            azar.append(("", h, a, a + 8, 0.0))
    palabras = {}
    for (hora, i, f, p) in leerPalabras():
        palabras.setdefault(hora, []).append((i, f, p))
    frags = []
    for tipo, lista in (("candidato", cand), ("dudoso", dudas), ("azar", azar)):
        for (slogan, hora, a, b, sim) in lista:
            if tipo == "azar":
                ca, cb = a, b
            else:
                ca, cb = max(0, a - CONTEXTO), min(3600, b + CONTEXTO)
            frags.append({"tipo": tipo, "sugerido": slogan, "sim": round(sim, 3), "hora": hora,
                          "ini": round(ca, 2), "fin": round(cb, 2),
                          "texto": textoDe(palabras, hora, ca, cb)})
    random.shuffle(frags)
    n_doble = int(round(PORC_DOBLE * len(frags)))
    for i, fr in enumerate(frags):
        fr["id"] = f"{dia}_{i + 1:04d}"
        fr["necesita"] = 2 if i < n_doble else 1
    random.shuffle(frags)
    for i, fr in enumerate(frags):
        guardarClip(fr["hora"], fr["ini"], fr["fin"],
                    os.path.join(carpeta, fr["id"] + ".mp3"), os.path.join(carpeta, fr["id"] + ".jpg"))
        if i % 50 == 0:
            print(f"{i}/{len(frags)} clips")
    with open(os.path.join(salida, f"fragmentos_{dia}.json"), "w", encoding="utf-8") as f:
        json.dump(frags, f, ensure_ascii=False, indent=0)
    # SQL para cargar en Supabase (lo pega el responsable en el SQL Editor)
    with open(os.path.join(salida, f"cargar_fragmentos_{dia}.sql"), "w", encoding="utf-8") as f:
        f.write("insert into public.etq_fragmentos(id, dia, hora, ini, fin, tipo, sugerido, similitud, texto, necesita) values\n")
        filas = [f"({sqlTexto(x['id'])},{sqlTexto(dia)},{sqlTexto(x['hora'])},{x['ini']},{x['fin']},"
                 f"{sqlTexto(x['tipo'])},{sqlTexto(x['sugerido'])},{x['sim']},{sqlTexto(x['texto'])},{x['necesita']})"
                 for x in frags]
        f.write(",\n".join(filas) + "\non conflict (id) do nothing;\n")
    print(f"{len(cand)} candidatos, {len(dudas)} dudosos, {len(azar)} al azar = {len(frags)} fragmentos;"
          f" {n_doble} los etiquetan 2 personas")


if __name__ == "__main__":
    mainProcess(sys.argv)
