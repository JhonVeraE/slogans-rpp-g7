# main.py
# Programa principal del examen final: identificacion de slogans en el streaming de RPP.
# mainProcess llama, en orden, a los sub-procedimientos de cada paso de la metodologia.
# Cada paso tambien se puede correr solo (python pX_....py), porque la grabacion dura horas
# y el etiquetado lo hace el grupo en la pagina web entre un paso y otro.
#
# uso:  python main.py <paso>      paso = adquisicion | candidatos | etiquetado | modelo | web | todo

import os
import sys

K = 1.0                      # segundos por bloque (ver la justificacion en el informe)
CODIGO_GRUPO = os.environ.get("CODIGO_GRUPO", "")   # codigo privado del grupo (no se publica)


def pasoAdquisicion(horas=12):
    import p1_grabar, p2_convertir, p3_transcribir
    p1_grabar.mainProcess(horas)                # 1. adquisicion: graba el streaming por horas
    p2_convertir.mainProcess(solo_cerrados=False)   # 2. almacenamiento: AAC -> WAV 16 kHz mono
    p3_transcribir.mainProcess()                 # 3. texto de cada hora con Whisper


def pasoCandidatos():
    import p4_candidatos, p4b_referencias, p4c_fragmentos
    p4_candidatos.mainProcess(["p4"])            # 4. frases repetidas = posibles slogans
    p4b_referencias.mainProcess()                # 4b. una referencia de audio por slogan
    for dia in ("d1", "d1b", "d2"):              # 4c. fragmentos de 8 s para escuchar
        p4c_fragmentos.mainProcess(["p4c", dia, "etiquetado_web"])


def pasoEtiquetado():
    import p4d_cargar_supabase, p6_etiquetar
    p4d_cargar_supabase.exportar(CODIGO_GRUPO)   # 5. etiquetas manuales del grupo
    p6_etiquetar.mainProcess(["p6"])             # 6. kappa y etiqueta final de cada fragmento


def pasoModelo():
    import p5_segmentar, p6_etiquetar, p7_atributos, p8_eda_pca, p9_modelo, p11_figuras_informe
    p5_segmentar.segmentarTodo(K)                # 7. segmentacion en bloques de k segundos
    p6_etiquetar.mainProcess(["p6", str(K)])     # 8. cada bloque toma su etiqueta y se renombra
    p7_atributos.construirDataset(K)             # 9. dataset: estadisticas + FFT + MFCC
    p8_eda_pca.mainProcess(["p8", str(K)])       # 10. EDA, preparacion de datos y PCA 3D
    p9_modelo.mainProcess(["p9", str(K)])        # 11. k-fold + SMOTE + MLP + evaluacion
    p11_figuras_informe.mainProcess()            # 12. cuadros y figuras de evidencia
    import p13_evaluacion_continua
    p13_evaluacion_continua.mainProcess()        # prueba del modelo sobre las 25 horas


def pasoWeb():
    import p10_web
    p10_web.mainProcess()                        # 13. pagina web en tiempo real


def mainProcess(argv):
    paso = argv[1] if len(argv) > 1 else "modelo"
    if paso in ("adquisicion", "todo"):
        pasoAdquisicion()
    if paso in ("candidatos", "todo"):
        pasoCandidatos()
    if paso in ("etiquetado", "todo"):
        pasoEtiquetado()
    if paso in ("modelo", "todo"):
        pasoModelo()
    if paso in ("web", "todo"):
        pasoWeb()


if __name__ == "__main__":
    mainProcess(sys.argv)
