# p8_eda_pca.py
# Paso 8: EDA, preparacion de datos y visualizacion con PCA
#   - conteo por clase (para ver el desbalance)
#   - histogramas de los atributos que mas separan las clases
#   - ranking de atributos con ANOVA F e informacion mutua
#   - preparacion: nulos, extremos (rango intercuartil), normalizacion, encoder de la clase
#   - PCA en 3 componentes, centroides de cada clase y matriz de distancias entre centroides

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.preprocessing import LabelEncoder, StandardScaler

from comun import BASE

CARPETA_FIG = os.path.join(BASE, "figuras")
CARPETA_RES = os.path.join(BASE, "resultados")


def cargar(k):
    df = pd.read_csv(os.path.join(BASE, f"dataset_k{k}.csv"))
    atributos = [c for c in df.columns if c not in ("archivo", "grupo", "etiqueta")]
    return df, atributos


def conteoClases(df):
    c = df.etiqueta.value_counts()
    print(c.to_string())
    c.to_csv(os.path.join(CARPETA_RES, "p8_conteo_clases.csv"))
    return c


def rankingAtributos(df, atributos):
    X = df[atributos].values
    y = df.etiqueta.values
    F, p = f_classif(X, y)
    mi = mutual_info_classif(X, y, random_state=0)
    r = pd.DataFrame({"atributo": atributos, "F_anova": F, "p_valor": p, "info_mutua": mi})
    r["puesto_F"] = r.F_anova.rank(ascending=False)
    r["puesto_MI"] = r.info_mutua.rank(ascending=False)
    r["puesto_promedio"] = (r.puesto_F + r.puesto_MI) / 2
    r = r.sort_values("puesto_promedio")
    r.to_csv(os.path.join(CARPETA_RES, "p8_ranking_atributos.csv"), index=False)
    print(r.head(15).to_string(index=False))
    return r


def poderIndividual(df, atributos):
    # pruebo cada atributo SOLO con un arbol pequeno: si ninguno solo llega alto,
    # se confirma que individualmente no diferencian las clases
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    y = df.etiqueta.values
    res = []
    for a in atributos:
        s = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=0),
                            df[[a]].values, y, cv=5, scoring="f1_macro").mean()
        res.append((a, s))
    res = pd.DataFrame(res, columns=["atributo", "f1_macro_solo"]).sort_values("f1_macro_solo", ascending=False)
    res.to_csv(os.path.join(CARPETA_RES, "p8_poder_individual.csv"), index=False)
    print("mejor atributo solo:", res.iloc[0].to_dict())
    return res


def histogramas(df, top):
    clases = sorted(df.etiqueta.unique())
    for a in top[:4]:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for c in clases:
            ax.hist(df.loc[df.etiqueta == c, a], bins=25, alpha=0.45, density=True, label=c)
        ax.set_title(a)
        ax.legend(fontsize=6, ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(CARPETA_FIG, f"p8_hist_{a}.png"), dpi=130)
        plt.close(fig)


def prepararDatos(df, atributos):
    antes = len(df)
    df = df.dropna(subset=atributos)
    nulos = antes - len(df)
    # extremos: fuera de [Q1 - 3 IQR, Q3 + 3 IQR] en algun atributo (uso 3 y no 1.5
    # porque el audio tiene colas largas y no quiero borrar slogans validos)
    q1, q3 = df[atributos].quantile(0.25), df[atributos].quantile(0.75)
    iqr = q3 - q1
    fuera = ((df[atributos] < q1 - 3 * iqr) | (df[atributos] > q3 + 3 * iqr)).sum(axis=1)
    # quito la fila si tiene extremos en mas del 10 % de atributos
    quitar = fuera > 0.10 * len(atributos)
    print(f"nulos quitados: {nulos}   filas con extremos quitadas: {quitar.sum()} de {len(df)}")
    df = df[~quitar].reset_index(drop=True)
    enc = LabelEncoder().fit(df.etiqueta)
    escala = StandardScaler().fit(df[atributos])
    return df, enc, escala


def visualizarPCA(df, atributos, escala):
    Z = escala.transform(df[atributos])
    pca = PCA(n_components=3, random_state=0).fit(Z)
    P = pca.transform(Z)
    print("varianza explicada:", np.round(pca.explained_variance_ratio_, 3),
          "total", round(pca.explained_variance_ratio_.sum(), 3))
    clases = sorted(df.etiqueta.unique())
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(clases):
        m = (df.etiqueta == c).values
        ax.scatter(P[m, 0], P[m, 1], P[m, 2], s=6 if c == "OTROS" else 12,
                   alpha=0.25 if c == "OTROS" else 0.8, color=cmap(i), label=c)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, "p8_pca3d.png"), dpi=140)
    plt.close(fig)
    # centroides y distancias
    cent = pd.DataFrame([P[(df.etiqueta == c).values].mean(axis=0) for c in clases],
                        index=clases, columns=["PC1", "PC2", "PC3"])
    D = pd.DataFrame(cdist(cent.values, cent.values), index=clases, columns=clases)
    cent.round(3).to_csv(os.path.join(CARPETA_RES, "p8_centroides.csv"))
    D.round(3).to_csv(os.path.join(CARPETA_RES, "p8_distancias_centroides.csv"))
    # pares mas cercanos y mas lejanos
    pares = [(D.iloc[i, j], clases[i], clases[j]) for i in range(len(clases)) for j in range(i + 1, len(clases))]
    pares.sort()
    print("mas cercanos:", [(round(d, 2), a, b) for d, a, b in pares[:4]])
    print("mas lejanos :", [(round(d, 2), a, b) for d, a, b in pares[-4:]])
    return pca, cent, D


def mainProcess(argv):
    k = float(argv[1])
    os.makedirs(CARPETA_FIG, exist_ok=True)
    os.makedirs(CARPETA_RES, exist_ok=True)
    df, atributos = cargar(k)
    conteoClases(df)
    df, enc, escala = prepararDatos(df, atributos)
    r = rankingAtributos(df, atributos)
    poderIndividual(df, atributos)
    histogramas(df, list(r.atributo))
    visualizarPCA(df, atributos, escala)
    df.to_csv(os.path.join(BASE, f"dataset_k{k}_preparado.csv"), index=False)


if __name__ == "__main__":
    mainProcess(sys.argv)
