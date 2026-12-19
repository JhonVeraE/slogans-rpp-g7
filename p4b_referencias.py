# p4b_referencias.py
# Paso 4b: para cada slogan candidato busco en el texto (palabra por palabra) una aparicion
# y saco su tiempo exacto de inicio y fin. Esa aparicion es la "muestra de referencia"
# que luego busco por huella de audio en las 12 horas (p4_candidatos.py sugerir slogans.csv)

import csv
import os

import numpy as np

from comun import BASE, leerAudio, normalizarTexto
from p4_candidatos import leerPalabras

# nombre del slogan y la frase que lo identifica (como la escribio Whisper, sin tildes)
SLOGANS = [
    ("RPP", "rpp confianza y credibilidad por todos los medios"),
    ("CAJA_ICA", "te acompana al ritmo de tu progreso"),
    ("PLUS_ENERGIA", "la energia que impulsa el desarrollo sostenible del peru"),
    ("INCA_KOLA", "cuando nos unimos el peru sabe mas"),
    ("CARITAS", "mira con el corazon"),
    ("MINSA_DENGUE", "una tension a tiempo puede salvar tu vida"),
    ("APUESTA_TOTAL", "celebrar en apuesta total"),
    ("CAJA_AREQUIPA", "saca tu credito hoy"),
    ("HEAD_SHOULDERS", "supersacheta te da mas"),
    ("MIBANCO", "mi banco con respaldo de"),
    ("HEYFIT", "la evolucion de las gaseosas"),
    ("INDRIVE", "la super app de movilidad"),
    # agregados con las 24 h (dia 2): anuncios que se repiten y no estaban en la lista
    ("INNOVA_SCHOOLS", "preparados para destacar en la vida real"),
    ("ASBANC", "bloquea al toque"),
]


def buscarFrase(palabras, frase):
    objetivo = frase.split()
    n = len(objetivo)
    hallados = []
    for i in range(len(palabras) - n + 1):
        if [p[3] for p in palabras[i:i + n]] == objetivo and palabras[i][0] == palabras[i + n - 1][0]:
            hallados.append((palabras[i][0], palabras[i][1], palabras[i + n - 1][2]))
    return hallados


def estirar(a, b, minimo=2.5):
    # una plantilla muy corta (1 s) se confunde con cualquier voz parecida,
    # por eso la estiro hasta 2.5 s como minimo (mitad antes, mitad despues)
    if b - a < minimo:
        extra = (minimo - (b - a)) / 2
        a, b = max(0.0, a - extra), b + extra
    return a, b


def elegirReferencia(apariciones, umbral=0.85, max_n=25):
    # la misma frase puede venir en varias grabaciones (jingle o locutor en vivo).
    # Comparo todas contra todas y me quedo con la version que mas se repite igualita.
    from comun import huella
    from p4_candidatos import similitud
    paso = max(1, len(apariciones) // max_n)
    ap = [(h,) + estirar(a, b) for (h, a, b) in apariciones[::paso]]
    plantillas = [huella(leerAudio(h, a, b)) for (h, a, b) in ap]
    ventanas = [huella(leerAudio(h, max(0, a - 1.5), b + 1.5)) for (h, a, b) in ap]
    votos = []
    for i, T in enumerate(plantillas):
        v = 0
        for j, V in enumerate(ventanas):
            if i != j and V.shape[1] > T.shape[1] and similitud(V, T).max() >= umbral:
                v += 1
        votos.append(v)
    mejor = int(np.argmax(votos))
    return ap[mejor], votos[mejor] + 1, len(ap)


def mainProcess(solo_nuevos=False):
    # solo_nuevos: conservo las referencias que ya estan en slogans.csv (con ellas se
    # armaron los fragmentos del dia 1) y solo busco las de los slogans agregados
    palabras = leerPalabras()
    filas = []
    ruta = os.path.join(BASE, "slogans.csv")
    if solo_nuevos and os.path.exists(ruta):
        viejas = list(csv.reader(open(ruta, encoding="utf-8")))[1:]
        filas = viejas
    ya = {f[0] for f in filas}
    for nombre, frase in SLOGANS:
        if nombre in ya:
            continue
        h = buscarFrase(palabras, normalizarTexto(frase))
        if h:
            (hora, a, b), iguales, revisadas = elegirReferencia(h)
            print(f"{nombre:15s} {len(h):3d} veces en el texto; la version elegida se repite "
                  f"igual en {iguales} de {revisadas}")
            filas.append([nombre, hora, round(a, 2), round(b, 2), frase, len(h)])
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nombre", "hora", "inicio", "fin", "frase", "veces_texto"])
        w.writerows(filas)


if __name__ == "__main__":
    import sys
    mainProcess(solo_nuevos=len(sys.argv) > 1 and sys.argv[1] == "nuevos")
