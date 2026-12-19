# p5_segmentar.py
# Paso 5: segmentacion en bloques de k segundos
#   A) ejemplos: tomo un slogan y lo corto con k = 0.1, 0.5, 1, 2, 3, 4, 5
#      para cada k guardo la forma de onda, el espectrograma y el texto de cada bloque
#   B) segmentado final: corto todas las horas con el k elegido y guardo cada bloque
#      como un wav en segmentos/k<k>/ (estos son los archivos que luego renombro con la etiqueta)

import csv
import glob
import os
import sys

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from comun import BASE, CARPETA_TXT, SR, leerAudio, listaHoras, nombreHora

CARPETA_FIG = os.path.join(BASE, "figuras")
CARPETA_SEG = os.path.join(BASE, "segmentos")
VALORES_K = [0.1, 0.5, 1, 2, 3, 4, 5]


def leerPalabras(hora):
    ruta = os.path.join(CARPETA_TXT, hora + "_palabras.csv")
    with open(ruta, encoding="utf-8") as f:
        return [(float(r["inicio"]), float(r["fin"]), r["palabra"]) for r in csv.DictReader(f)]


def textoDeBloque(palabras, a, b):
    # una palabra pertenece al bloque si su punto medio cae dentro del bloque
    return " ".join(p for (i, f, p) in palabras if a <= (i + f) / 2 < b)


def ejemplosK(hora, inicio, fin, nombre, margen=0.5):
    # corto la zona [inicio - margen, fin + margen] en bloques de k segundos
    os.makedirs(CARPETA_FIG, exist_ok=True)
    palabras = leerPalabras(hora)
    a0, b0 = inicio - margen, fin + margen
    filas = []
    for k in VALORES_K:
        cortes = np.arange(a0, b0, k)
        n = len(cortes)
        mostrar = min(n, 12)          # para k = 0.1 hay muchos bloques, muestro 12
        fig, ejes = plt.subplots(2, mostrar, figsize=(max(2.0 * mostrar, 6), 4.2), squeeze=False)
        for j in range(mostrar):
            a = cortes[j] if n <= 12 else cortes[int(j * n / mostrar)]
            b = a + k
            y = leerAudio(hora, a, b)
            txt = textoDeBloque(palabras, a, b)
            filas.append([nombre, k, round(a, 2), round(b, 2), txt])
            ejes[0, j].plot(np.arange(len(y)) / SR, y, lw=0.4)
            ejes[0, j].set_ylim(-1, 1)
            ejes[0, j].set_title(f"{a - inicio:+.1f}s\n{txt[:18]}", fontsize=6)
            ejes[0, j].axis("off")
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=128)), ref=np.max)
            librosa.display.specshow(S, sr=SR, hop_length=128, y_axis="hz" if j == 0 else None,
                                     ax=ejes[1, j], cmap="magma")
            ejes[1, j].set_xlabel("")
            if j:
                ejes[1, j].set_yticks([])
        fig.suptitle(f"{nombre}: k = {k} s  ({n} bloques)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(CARPETA_FIG, f"p5_{nombre}_k{k}.png"), dpi=130)
        plt.close(fig)
    with open(os.path.join(CARPETA_FIG, f"p5_{nombre}_textos.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["slogan", "k", "inicio", "fin", "texto"])
        w.writerows(filas)
    print("ejemplos de k guardados para", nombre)


def zonasEscuchadas():
    # solo corto los bloques que caen dentro de los fragmentos que el grupo escucho y etiqueto
    # (cortar las 25 horas completas con k = 1 s serian ~90 000 archivos que no tienen etiqueta)
    import json
    with open(os.path.join(BASE, "resultados", "consenso_fragmentos.json"), encoding="utf-8") as f:
        final = json.load(f)
    zonas = {}
    for x in final.values():
        zonas.setdefault(x["hora"], []).append((x["ini"], x["fin"]))
    return zonas


def segmentarTodo(k):
    carpeta = os.path.join(CARPETA_SEG, f"k{k}")
    os.makedirs(carpeta, exist_ok=True)
    zonas = zonasEscuchadas()
    total = 0
    for ruta in listaHoras():
        hora = nombreHora(ruta)
        if hora not in zonas:
            continue
        y, _ = sf.read(ruta, dtype="float32")
        largo = int(k * SR)
        for i in range(len(y) // largo):
            t0 = i * k
            if not any(a <= t0 and t0 + k <= b for a, b in zonas[hora]):
                continue
            nombre = f"{hora}_{i:05d}_{t0:07.1f}.wav"
            destino = os.path.join(carpeta, nombre)
            if not os.path.exists(destino):
                sf.write(destino, y[i * largo:(i + 1) * largo], SR, subtype="PCM_16")
            total += 1
        print(hora, "listo")
    print(f"{total} segmentos de {k} s en {carpeta}")


def mainProcess(argv):
    if len(argv) >= 2 and argv[1] == "todo":
        segmentarTodo(float(argv[2]))
    else:
        # uso: python p5_segmentar.py <hora> <inicio> <fin> <nombre>
        ejemplosK(argv[1], float(argv[2]), float(argv[3]), argv[4])


if __name__ == "__main__":
    mainProcess(sys.argv)
