# p4d_cargar_supabase.py
# Sube la lista de fragmentos de un dia a Supabase (funcion etq_cargar, pide el codigo del grupo)
# y sirve tambien para descargar todas las etiquetas del grupo (etq_exportar).
# uso:  python p4d_cargar_supabase.py cargar d1 <codigo>
#       python p4d_cargar_supabase.py exportar <codigo>

import json
import os
import sys
import urllib.request

from comun import BASE

URL = "https://frkkmlljujsjcvizmpuo.supabase.co"
CLAVE_PUBLICA = "sb_publishable_2QHk_bhQpv1n-EiAbS0i0A_oqampSZA"   # clave publica (va en la web)


def rpc(funcion, datos):
    req = urllib.request.Request(f"{URL}/rest/v1/rpc/{funcion}", data=json.dumps(datos).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "apikey": CLAVE_PUBLICA,
                                          "Authorization": f"Bearer {CLAVE_PUBLICA}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or "null")


def cargar(dia, codigo):
    frags = json.load(open(os.path.join(BASE, "etiquetado_web", f"fragmentos_{dia}.json"), encoding="utf-8"))
    for f in frags:
        f["dia"] = dia
    n = rpc("etq_cargar", {"p_codigo": codigo, "p_fragmentos": frags})
    print(f"{n} fragmentos nuevos cargados ({len(frags)} en el archivo)")


def exportar(codigo):
    filas = rpc("etq_exportar", {"p_codigo": codigo})
    ruta = os.path.join(BASE, "etiquetas_grupo.json")
    json.dump(filas, open(ruta, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(filas)} etiquetas descargadas -> {ruta}")


if __name__ == "__main__":
    if sys.argv[1] == "cargar":
        cargar(sys.argv[2], sys.argv[3])
    else:
        exportar(sys.argv[2])
