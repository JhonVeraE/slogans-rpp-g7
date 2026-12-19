# -*- coding: utf-8 -*-
"""
Paso 1 - Adquisicion de datos.
Graba el streaming de RPP en archivos de 1 hora y cada minuto anota
la hora real y el tamano de los archivos en evidencia/log_tamano.csv.

Uso:  python p1_grabar.py [horas]      (por defecto 12 horas)
Para cortar antes: Ctrl+C (el archivo queda bien guardado).
"""
import csv
import ctypes
import datetime as dt
import os
import sys
import time
import urllib.request

URL = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio"
BASE = os.path.dirname(os.path.abspath(__file__))
CARPETA_AUDIO = os.path.join(BASE, "audio")
CARPETA_EVID = os.path.join(BASE, "evidencia")
SEG_POR_ARCHIVO = 3600       # un archivo nuevo cada hora
SEG_ENTRE_LOGS = 60          # cada minuto se anota el tamano
BLOQUE = 16 * 1024           # bytes que se leen cada vez


def ahora():
    return dt.datetime.now()


def texto(t):
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def evento(msg):
    linea = f"[{texto(ahora())}] {msg}"
    print(linea, flush=True)
    with open(os.path.join(CARPETA_EVID, "eventos.log"), "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def no_dormir(activar):
    # Evita que Windows suspenda la PC mientras graba
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        estado = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if activar else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(estado)


def abrir_stream():
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    resp = urllib.request.urlopen(req, timeout=20)
    evento(f"Conectado: HTTP {resp.status}, tipo {resp.headers.get('Content-Type')}")
    return resp


def mainProcess(horas):
    os.makedirs(CARPETA_AUDIO, exist_ok=True)
    os.makedirs(CARPETA_EVID, exist_ok=True)
    log_path = os.path.join(CARPETA_EVID, "log_tamano.csv")
    nuevo = not os.path.exists(log_path)
    log = open(log_path, "a", newline="", encoding="utf-8")
    w = csv.writer(log)
    if nuevo:
        w.writerow(["hora_real", "archivo", "bytes_archivo", "bytes_total",
                    "segundos_grabados", "reconexiones"])

    inicio = ahora()
    fin = inicio + dt.timedelta(hours=horas)
    evento(f"INICIO de la grabacion. Termina a las {texto(fin)} ({horas} h)")
    no_dormir(True)

    total, reconexiones = 0, 0
    archivo, f_audio, bytes_archivo, inicio_archivo = None, None, 0, None
    proximo_log = time.time()
    resp = None
    try:
        while ahora() < fin:
            # archivo nuevo cada hora
            if f_audio is None or (ahora() - inicio_archivo).total_seconds() >= SEG_POR_ARCHIVO:
                if f_audio:
                    f_audio.close()
                    evento(f"Cerrado {archivo} ({bytes_archivo:,} bytes)")
                inicio_archivo = ahora()
                archivo = "rpp_" + inicio_archivo.strftime("%Y%m%d_%H%M%S") + ".aac"
                f_audio = open(os.path.join(CARPETA_AUDIO, archivo), "wb")
                bytes_archivo = 0
                evento(f"Nuevo archivo {archivo}")
            try:
                if resp is None:
                    resp = abrir_stream()
                datos = resp.read(BLOQUE)
                if not datos:
                    raise ConnectionError("el servidor cerro la conexion")
                f_audio.write(datos)
                bytes_archivo += len(datos)
                total += len(datos)
            except Exception as e:
                reconexiones += 1
                evento(f"Corte ({e}). Reconectando, intento {reconexiones}...")
                resp = None
                f_audio.flush()
                time.sleep(min(30, 2 * reconexiones))
                continue
            if time.time() >= proximo_log:
                f_audio.flush()
                seg = (ahora() - inicio).total_seconds()
                w.writerow([texto(ahora()), archivo, bytes_archivo, total, round(seg), reconexiones])
                log.flush()
                print(f"{texto(ahora())}  {archivo}  {bytes_archivo/1e6:7.1f} MB  "
                      f"total {total/1e6:7.1f} MB  {seg/3600:5.2f} h", flush=True)
                proximo_log += SEG_ENTRE_LOGS
    except KeyboardInterrupt:
        evento("Detenido a mano con Ctrl+C")
    finally:
        if f_audio:
            f_audio.close()
        w.writerow([texto(ahora()), archivo, bytes_archivo, total,
                    round((ahora() - inicio).total_seconds()), reconexiones])
        log.close()
        no_dormir(False)
        evento(f"FIN de la grabacion. Total {total:,} bytes, {reconexiones} reconexiones")


if __name__ == "__main__":
    mainProcess(float(sys.argv[1]) if len(sys.argv) > 1 else 12)
