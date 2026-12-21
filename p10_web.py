# p10_web.py
# Paso 10: pagina web en tiempo real
#   - un hilo lee el streaming de RPP con ffmpeg (16 kHz mono) y lo corta en bloques de k segundos
#   - a cada bloque le saco los mismos atributos del entrenamiento (p7) y lo clasifico con la red (p9)
#   - regla para contar un slogan:
#       * un bloque "sugiere" un slogan si la red le da probabilidad >= UMBRAL
#       * los bloques del mismo slogan separados por menos de JUNTAR s forman UNA aparicion
#         (asi un anuncio no se cuenta 3 veces si en medio un bloque salio OTROS)
#       * la aparicion se confirma si tiene al menos 2 bloques; si no, queda como "probable"
#   - de cada aparicion confirmada guardo el audio para poder verificar si acerto
#   - la pagina muestra: el audio en vivo, la linea de tiempo, las apariciones y las estadisticas
# Ejecutar:  python p10_web.py      y abrir http://localhost:8000

import collections
import csv
import datetime
import io
import os
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

import imageio_ffmpeg
import joblib
import numpy as np
import soundfile as sf
from flask import Flask, Response, jsonify, render_template_string, send_from_directory

from comun import BASE, SR, huella, leerAudio
from p4_candidatos import similitud
from p7_atributos import atributosSegmento

URL_RADIO = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio"
K = float(os.environ.get("K_SEGUNDOS", "1"))
UMBRAL = float(os.environ.get("UMBRAL", "0.8"))
JUNTAR = float(os.environ.get("JUNTAR", "4"))      # segundos de hueco que todavia cuentan como el mismo anuncio
MIN_BLOQUES = 2
CORTOS = {"HEYFIT", "CAJA_AREQUIPA"}              # slogans < 1.5 s: basta 1 bloque muy seguro
CON_HUELLA = {"MIBANCO", "CARITAS"}               # se cuentan solo si el audio coincide con el anuncio real
UMBRAL_HUELLA = 0.85
UMBRAL_SOLO = 0.95
RUTA_MODELO = os.path.join(BASE, "modelo", "modelo_slogans.joblib")
CARPETA_CLIPS = os.path.join(BASE, "clips_web")
LIMA = ZoneInfo("America/Lima")
MAX_LINEA = 3600                                   # ultima hora de bloques para la linea de tiempo
MAX_CLIPS = 200

NOMBRES = {"RPP": "RPP", "MINSA_DENGUE": "MINSA (dengue)", "INCA_KOLA": "Inca Kola",
           "PLUS_ENERGIA": "Plus Energía", "CAJA_AREQUIPA": "Caja Arequipa", "CAJA_ICA": "Caja Ica",
           "CARITAS": "Cáritas", "INNOVA_SCHOOLS": "Innova Schools", "HEYFIT": "Heyfit",
           "MIBANCO": "Mibanco", "OTROS": "OTROS"}

app = Flask(__name__)
estado = {
    "inicio": datetime.datetime.now(LIMA),
    "linea": collections.deque(maxlen=MAX_LINEA),
    "apariciones": [],
    "pendientes": [],
    "abierta": None,         # aparicion que todavia puede crecer
    "bloques": 0,
    "ms": collections.deque(maxlen=200),
    "conectado": False,
    "error": "",
    "audio": collections.deque(maxlen=int(40 / K)),   # ultimos 40 s de audio para los clips
}
candado = threading.Lock()


def cargarModelo():
    if os.path.exists(RUTA_MODELO):
        return joblib.load(RUTA_MODELO)
    return None


def clasificarBloque(m, y):
    if m is None:
        return "SIN_MODELO", 0.0, []
    d = atributosSegmento(y)
    x = np.array([[d[a] for a in m["atributos"]]])
    p = m["red"].predict_proba(m["escala"].transform(x))[0]
    orden = np.argsort(p)[::-1][:3]
    top = [(m["clases"][i], round(float(p[i]), 3)) for i in orden]
    clase, prob = top[0]
    if clase != "OTROS" and prob < UMBRAL:
        return "OTROS", prob, top
    return clase, prob, top


def coincideHuella(a):
    with open(os.path.join(BASE, "slogans.csv"), encoding="utf-8") as f:
        s = next(s for s in csv.DictReader(f) if s["nombre"] == a["clase"])
    ref = huella(leerAudio(s["hora"], float(s["inicio"]), float(s["fin"])))
    t_ini, t_fin = a["ini"].timestamp(), a["fin"].timestamp()
    trozos = [y for (t, y) in estado["audio"] if t_ini - 4 <= t <= t_fin + 4]
    return bool(trozos) and similitud(huella(np.concatenate(trozos)), ref).max() >= UMBRAL_HUELLA


def confirmar(a):
    a["confirmada"] = True
    guardarClip(a)
    estado["apariciones"].append(a)


def cerrarAparicion(a):
    # se llama cuando la aparicion ya no puede crecer
    if a["clase"] in CON_HUELLA:
        estado["pendientes"].append(a)        # espero el audio que sigue antes de comparar
    elif a["bloques"] >= MIN_BLOQUES or (a["clase"] in CORTOS and max(a["probs"]) >= UMBRAL_SOLO):
        confirmar(a)


def revisarPendientes(ahora):
    for a in list(estado["pendientes"]):
        if (ahora - a["fin"]).total_seconds() >= 4:
            estado["pendientes"].remove(a)
            if coincideHuella(a):
                confirmar(a)


def guardarClip(a):
    os.makedirs(CARPETA_CLIPS, exist_ok=True)
    nombre = f"{a['ini'].strftime('%Y%m%d_%H%M%S')}_{a['clase']}.wav"
    t_fin = a["fin"].timestamp()
    trozos = [y for (t, y) in estado["audio"] if a["ini"].timestamp() - 2 <= t <= t_fin + 1]
    if trozos:
        sf.write(os.path.join(CARPETA_CLIPS, nombre), np.concatenate(trozos), SR, subtype="PCM_16")
        a["clip"] = nombre
    viejos = sorted(os.listdir(CARPETA_CLIPS))
    for v in viejos[:-MAX_CLIPS]:
        os.remove(os.path.join(CARPETA_CLIPS, v))


def registrar(clase, prob, top, y, ms):
    ahora = datetime.datetime.now(LIMA)
    with candado:
        estado["bloques"] += 1
        estado["ms"].append(ms)
        estado["audio"].append((ahora.timestamp(), y))
        estado["linea"].append({"t": ahora.strftime("%H:%M:%S"), "clase": clase, "prob": round(prob, 3)})
        estado["top"] = top
        revisarPendientes(ahora)
        a = estado["abierta"]
        if clase not in ("OTROS", "SIN_MODELO"):
            if a and a["clase"] == clase and (ahora - a["fin"]).total_seconds() <= JUNTAR:
                a["fin"] = ahora
                a["bloques"] += 1
                a["probs"].append(prob)
            else:
                if a:
                    cerrarAparicion(a)
                estado["abierta"] = {"clase": clase, "ini": ahora, "fin": ahora, "bloques": 1,
                                     "probs": [prob], "confirmada": False, "clip": None}
        elif a and (ahora - a["fin"]).total_seconds() > JUNTAR:
            cerrarAparicion(a)
            estado["abierta"] = None


def hiloRadio():
    m = cargarModelo()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    largo = int(K * SR) * 2          # bytes por bloque (16 bits)
    while True:
        try:
            proc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-reconnect", "1",
                                     "-reconnect_streamed", "1", "-i", URL_RADIO,
                                     "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                                    stdout=subprocess.PIPE)
            estado["conectado"] = True
            buf = b""
            while True:
                datos = proc.stdout.read(4096)
                if not datos:
                    break
                buf += datos
                while len(buf) >= largo:
                    bloque, buf = buf[:largo], buf[largo:]
                    y = np.frombuffer(bloque, dtype=np.int16).astype(np.float32) / 32768.0
                    t0 = time.perf_counter()
                    clase, prob, top = clasificarBloque(m, y)
                    registrar(clase, prob, top, y, (time.perf_counter() - t0) * 1000)
        except Exception as e:
            estado["error"] = str(e)
        estado["conectado"] = False
        time.sleep(5)                 # si se corta, espero y me reconecto


def resumen():
    veces, segundos = collections.Counter(), collections.Counter()
    for a in estado["apariciones"]:
        veces[a["clase"]] += 1
        segundos[a["clase"]] += (a["fin"] - a["ini"]).total_seconds() + K
    return [{"slogan": c, "nombre": NOMBRES[c], "veces": veces[c], "segundos": round(segundos[c], 1)}
            for c in NOMBRES if c != "OTROS"]


def filaAparicion(a):
    return {"slogan": a["clase"], "nombre": NOMBRES.get(a["clase"], a["clase"]),
            "inicio": a["ini"].strftime("%Y-%m-%d %H:%M:%S"), "fin": a["fin"].strftime("%H:%M:%S"),
            "duracion": round((a["fin"] - a["ini"]).total_seconds() + K, 1),
            "prob": round(float(np.mean(a["probs"])), 3), "bloques": a["bloques"], "clip": a["clip"]}


PAGINA = open(os.path.join(BASE, "web_tiempo_real.html"), encoding="utf-8").read() \
    if os.path.exists(os.path.join(BASE, "web_tiempo_real.html")) else "<h1>falta web_tiempo_real.html</h1>"


@app.route("/")
def inicio():
    return render_template_string(PAGINA, k=K, umbral=UMBRAL, juntar=JUNTAR, url=URL_RADIO,
                                  nombres=NOMBRES)


@app.route("/api/estado")
def apiEstado():
    with candado:
        ms = list(estado["ms"])
        abierta = estado["abierta"]
        return jsonify({
            "linea": list(estado["linea"]),
            "tabla": resumen(),
            "apariciones": [filaAparicion(a) for a in reversed(estado["apariciones"][-100:])],
            "probable": abierta["clase"] if abierta else None,
            "top": estado.get("top", []),
            "bloques": estado["bloques"],
            "ms": round(float(np.mean(ms)), 1) if ms else 0,
            "minutos": int((datetime.datetime.now(LIMA) - estado["inicio"]).total_seconds() // 60),
            "inicio": estado["inicio"].strftime("%d/%m/%Y %H:%M"),
            "conectado": estado["conectado"],
            "ahora": datetime.datetime.now(LIMA).strftime("%H:%M:%S"),
        })


@app.route("/api/apariciones.csv")
def apiCsv():
    with candado:
        filas = [filaAparicion(a) for a in estado["apariciones"]]
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=["slogan", "nombre", "inicio", "fin", "duracion", "prob", "bloques", "clip"])
    w.writeheader()
    w.writerows(filas)
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=apariciones_rpp.csv"})


@app.route("/clips/<path:nombre>")
def clip(nombre):
    return send_from_directory(CARPETA_CLIPS, nombre)


def mainProcess():
    threading.Thread(target=hiloRadio, daemon=True).start()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True)


if __name__ == "__main__":
    mainProcess()
