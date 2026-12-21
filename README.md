# Identificación de slogans en el streaming de RPP — Grupo 7

Examen final de **Analítica de Datos** (FIIS-UNI, 2026-II). Este repositorio tiene el código, los
datos procesados y las evidencias de cada paso. El audio (25 h, ~1.4 GB) no se sube por su tamaño.

**Web en tiempo real:** https://rpp-slogans-g7.veraejhonantony.workers.dev
**Página de etiquetado del grupo:** https://rpp-etiquetado.pages.dev
**Informe final:** [final_ae2_g7_bonifacio.ccohuanqui.cordova.farfan.vera.pdf](final_ae2_g7_bonifacio.ccohuanqui.cordova.farfan.vera.pdf)

Integrantes: Bonifacio Cutipa Jhosep Angel · Ccohuanqui Chancoaña Gian Cristofer ·
Cordova Holguin Abed Leonel · Farfan Padilla Bryan Percy · Vera Estela Jhon Antony

## Dónde está el resultado de cada paso

| Paso | Código | Resultados / evidencia |
|---|---|---|
| 1. Grabación del streaming (≥ 8 h) | `p1_grabar.py` | `evidencia/capturas/`, `evidencia/capturas_d2/`, `evidencia/eventos.log`, `evidencia/log_tamano.csv` |
| 2. Conversión AAC → WAV 16 kHz | `p2_convertir.py` | (audio no publicado) |
| 3. Transcripción con Whisper | `p3_transcribir.py` | `transcripcion/`, `evidencia/p3_*.log` |
| 4. Candidatos a slogan y huella de audio | `p4_candidatos.py`, `p4b_referencias.py`, `p4c_fragmentos.py` | `candidatos/`, `slogans.csv`, `etiquetas_sugeridas/` |
| 5. Etiquetado manual del grupo | `p4d_cargar_supabase.py`, `pagina_etiquetado/` | `etiquetas_grupo.json`, `evidencia/capturas_etiquetado/` |
| 6. Segmentación en bloques de k s y ejemplos de k | `p5_segmentar.py` | `figuras/p5_*.png`, `resultados/` |
| 7. Etiqueta de cada bloque, acuerdo (kappa) | `p6_etiquetar.py` | `etiquetas_segmentos_k1.0.csv`, `resultados/kappa_*.csv`, `evidencia/p6_*.log`, `evidencia/capturas_segmentos/` |
| 8. Dataset (estadísticas + FFT + MFCC + chroma) | `p7_atributos.py` | `dataset_k1.0.csv` |
| 9. EDA, preparación y PCA 3D | `p8_eda_pca.py` | `dataset_k1.0_preparado.csv`, `resultados/p8_*.csv`, `figuras/p8_*.png`, `evidencia/p8_eda_pca.log` |
| 10. Red neuronal (k-fold, SMOTE, barrido de neuronas) y evaluación | `p9_modelo.py` | `modelo/`, `resultados/p9_*.csv`, `figuras/p9_*.png`, `evidencia/p9_modelo.log` |
| 11. Web en tiempo real y regla de conteo | `web_navegador/` (navegador), `p10b_exportar_web.py`, `p12_regla_conteo.py`, `p10_web.py` (versión local en Python) | `evidencia/capturas_web/`, `resultados/p12_*.csv`, `evidencia/p12_regla_conteo.log` |
| 12. Cuadros y figuras del informe | `p11_figuras_informe.py`, `informe/` | `resultados/p11_*.csv`, `figuras/p11_*.png` |
| 13. Prueba en operación continua sobre las 25 horas | `p13_evaluacion_continua.py` | `resultados/p13_*.csv`, `evidencia/p13_evaluacion.log` |

El programa principal es `main.py` (`mainProcess`), que llama a cada paso en orden.

`web_navegador/probar_atributos.js` comprueba que los 70 atributos calculados en JavaScript
son iguales a los de Python (`node web_navegador/probar_atributos.js`).
