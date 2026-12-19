# p9_modelo.py
# Paso 9: entrenamiento y verificacion
#   - k-fold de 6 particiones (StratifiedGroupKFold): los bloques de una misma emision del
#     anuncio van juntos al mismo fold, si no el modelo "veria" el mismo audio en train y test
#   - SMOTE solo dentro del train de cada fold (nunca en test)
#   - red neuronal (MLP) de 3 capas ocultas; pruebo varias cantidades de neuronas en la capa del medio
#   - evaluo con: matriz de confusion, accuracy/precision/recall/F1, ROC-AUC uno contra todos,
#     y grafico de ganancia (lift) por clase

import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

from comun import BASE

CARPETA_FIG = os.path.join(BASE, "figuras")
CARPETA_RES = os.path.join(BASE, "resultados")
CARPETA_MOD = os.path.join(BASE, "modelo")
NEURONAS_MEDIO = [8, 16, 32, 64, 128, 256]
FOLDS = 6


def metaSmote(y, minimo=1200):
    # SMOTE sube cada slogan hasta 'minimo' filas sinteticas (OTROS queda como esta);
    # si igualara todo a OTROS (~4300) serian ~47 000 filas y el entrenamiento seria muy lento
    n = np.bincount(y)
    return {c: max(int(n[c]), minimo) for c in range(len(n)) if n[c] < minimo}


def crearRed(n_medio, semilla=0):
    # 3 capas ocultas: 128 -> n_medio -> 64
    return MLPClassifier(hidden_layer_sizes=(128, n_medio, 64), activation="relu",
                         alpha=1e-3, learning_rate_init=1e-3, max_iter=400,
                         early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=20, random_state=semilla)


def validacionCruzada(X, y, grupos, n_medio, guardar_prob=False):
    skf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    prob = np.zeros((len(y), len(np.unique(y))))
    f1s = []
    for f, (tr, te) in enumerate(skf.split(X, y, grupos)):
        esc = StandardScaler().fit(X[tr])
        Xtr, Xte = esc.transform(X[tr]), esc.transform(X[te])
        vecinos = max(1, min(5, np.bincount(y[tr]).min() - 1))
        Xtr, ytr = SMOTE(sampling_strategy=metaSmote(y[tr]), k_neighbors=vecinos, random_state=f).fit_resample(Xtr, y[tr])
        red = crearRed(n_medio, semilla=f).fit(Xtr, ytr)
        prob[te] = red.predict_proba(Xte)
        f1s.append(f1_score(y[te], prob[te].argmax(1), average="macro"))
    return np.array(f1s), prob


def barridoNeuronas(X, y, grupos):
    filas = []
    for n in NEURONAS_MEDIO:
        t0 = time.time()
        f1s, _ = validacionCruzada(X, y, grupos, n)
        filas.append({"neuronas_medio": n, "f1_media": f1s.mean(), "f1_desv": f1s.std(),
                      "segundos": time.time() - t0})
        print(f"n={n:4d}  F1 macro = {f1s.mean():.3f} +- {f1s.std():.3f}")
    r = pd.DataFrame(filas)
    r.to_csv(os.path.join(CARPETA_RES, "p9_barrido_neuronas.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.errorbar(r.neuronas_medio, r.f1_media, yerr=r.f1_desv, marker="o", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("neuronas en la capa del medio")
    ax.set_ylabel("F1 macro (6 folds)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, "p9_barrido_neuronas.png"), dpi=140)
    plt.close(fig)
    # elijo el menor n cuyo F1 este a menos de una desviacion del mejor (red mas simple)
    mejor = r.f1_media.idxmax()
    ok = r[r.f1_media >= r.f1_media[mejor] - r.f1_desv[mejor]]
    return int(ok.neuronas_medio.min())


def graficoGanancia(y, prob, clases):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c in range(len(clases)):
        if clases[c] == "OTROS":
            continue
        orden = np.argsort(-prob[:, c])
        aciertos = np.cumsum(y[orden] == c) / max(1, (y == c).sum())
        x = np.arange(1, len(y) + 1) / len(y)
        ax.plot(x, aciertos, lw=1, label=clases[c])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="azar")
    ax.set_xlabel("% de segmentos revisados (ordenados por probabilidad)")
    ax.set_ylabel("% del slogan encontrado")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, "p9_ganancia.png"), dpi=140)
    plt.close(fig)


def evaluar(y, prob, clases):
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred)
    pd.DataFrame(cm, index=clases, columns=clases).to_csv(os.path.join(CARPETA_RES, "p9_matriz_confusion.csv"))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=clases).plot(ax=ax, xticks_rotation=60, colorbar=False)
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, "p9_matriz_confusion.png"), dpi=140)
    plt.close(fig)
    rep = classification_report(y, pred, target_names=clases, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(os.path.join(CARPETA_RES, "p9_reporte_clases.csv"))
    auc = roc_auc_score(y, prob, multi_class="ovr", average=None)
    pd.Series(auc, index=clases).to_csv(os.path.join(CARPETA_RES, "p9_auc_por_clase.csv"))
    graficoGanancia(y, prob, clases)
    resumen = {"accuracy": accuracy_score(y, pred),
               "f1_macro": f1_score(y, pred, average="macro"),
               "auc_macro": float(np.mean(auc))}
    # falsas alarmas como en la web: bloques OTROS donde algun slogan pasa el umbral
    io = clases.index("OTROS")
    otros = prob[y == io]
    slog = np.delete(otros, io, axis=1).max(1)
    for u in (0.5, 0.8, 0.9, 0.95):
        resumen[f"falsa_alarma_otros_umbral_{u}"] = float(np.mean(slog >= u))
    print(json.dumps(resumen, indent=1))
    print(classification_report(y, pred, target_names=clases, zero_division=0))
    return resumen


def entrenarFinal(X, y, n_medio, enc, atributos):
    os.makedirs(CARPETA_MOD, exist_ok=True)
    esc = StandardScaler().fit(X)
    Xs = esc.transform(X)
    vecinos = max(1, min(5, np.bincount(y).min() - 1))
    Xs, ys = SMOTE(sampling_strategy=metaSmote(y), k_neighbors=vecinos, random_state=0).fit_resample(Xs, y)
    red = crearRed(n_medio).fit(Xs, ys)
    joblib.dump({"red": red, "escala": esc, "clases": list(enc.classes_),
                 "atributos": atributos}, os.path.join(CARPETA_MOD, "modelo_slogans.joblib"))
    print("modelo final guardado")


def mainProcess(argv):
    k = float(argv[1])
    os.makedirs(CARPETA_FIG, exist_ok=True)
    os.makedirs(CARPETA_RES, exist_ok=True)
    df = pd.read_csv(os.path.join(BASE, f"dataset_k{k}_preparado.csv"))
    atributos = [c for c in df.columns if c not in ("archivo", "grupo", "etiqueta")]
    enc = LabelEncoder().fit(df.etiqueta)
    X, y, g = df[atributos].values, enc.transform(df.etiqueta), df.grupo.values
    n = barridoNeuronas(X, y, g)
    print("neuronas elegidas en la capa del medio:", n)
    _, prob = validacionCruzada(X, y, g, n)
    evaluar(y, prob, list(enc.classes_))
    entrenarFinal(X, y, n, enc, atributos)


if __name__ == "__main__":
    mainProcess(sys.argv)
