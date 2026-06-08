# PIP INSTALL KAGGLEHUB PANDAS SCIKIT-LEARN

import numpy as np
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.naive_bayes import GaussianNB, MultinomialNB



# 1. CARREGAR DADOS

def carregar_dados():

    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "uciml/breast-cancer-wisconsin-data",
        "data.csv"
    )

    print("\nColunas:")
    print(df.columns.tolist())

    return df



# 2. PREPARAR DADOS

def preparar_dados(df):

    df = df.drop("id", axis=1)

    if "Unnamed: 32" in df.columns:
        df = df.drop("Unnamed: 32", axis=1)

    # M = maligno (1), B = benigno (0)
    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

    print("\nDistribuição:")
    print(df["diagnosis"].value_counts())

    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    return X, y



# 3. DIVIDIR DADOS

def dividir_dados(X, y):

    return train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )



# 4. SEPARAR FEATURES

def separar_features(X):

    X_cont = X.select_dtypes(include=["float64", "float32"])
    X_count = X.select_dtypes(include=["int64", "int32"])

    # Se não existir alguma categoria
    if X_cont.shape[1] == 0:
        X_cont = None

    if X_count.shape[1] == 0:
        X_count = None

    return X_cont, X_count



# 5. NORMALIZAÇÃO (apenas contínuas)

def normalizar_continuos(X_train, X_test):

    if X_train is None:
        return None, None, None

    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler



# 6. MODELO HÍBRIDO

class HybridNaiveBayes:

    def __init__(self, alpha=1.0):
        self.gauss = GaussianNB()
        self.multi = MultinomialNB(alpha=alpha)
        self.classes_ = None

    def fit(self, X_cont, X_count, y):

        self.classes_ = np.unique(y)

        if X_cont is not None:
            self.gauss.fit(X_cont, y)

        if X_count is not None:
            self.multi.fit(X_count, y)

    def predict(self, X_cont, X_count):

        log_prob = None

        if X_cont is not None:
            log_prob = self.gauss.predict_log_proba(X_cont)

        if X_count is not None:
            log_multi = self.multi.predict_log_proba(X_count)
            log_prob = log_multi if log_prob is None else log_prob + log_multi

        return self.classes_[np.argmax(log_prob, axis=1)]



# 7. AVALIAÇÃO

def avaliar(y_test, y_pred):

    print(f"\nAcurácia: {accuracy_score(y_test, y_pred):.4f}")

    print("\nRelatório:")
    print(classification_report(y_test, y_pred))

    print("\nMatriz de confusão:")
    print(confusion_matrix(y_test, y_pred))

    # foco em maligno
    total = (y_test == 1).sum()
    detectados = ((y_test == 1) & (y_pred == 1)).sum()

    print(f"\nDetecção de malignos: {(detectados/total)*100:.2f}%")



# 8. PIPELINE

df = carregar_dados()

X, y = preparar_dados(df)

X_train, X_test, y_train, y_test = dividir_dados(X, y)

# separar features
Xc_train, Xk_train = separar_features(X_train)
Xc_test, Xk_test = separar_features(X_test)

# normalizar contínuas
Xc_train, Xc_test, scaler = normalizar_continuos(Xc_train, Xc_test)

# converter contagem para numpy
if Xk_train is not None:
    Xk_train = Xk_train.values
    Xk_test = Xk_test.values

# modelo híbrido com Laplace
modelo = HybridNaiveBayes(alpha=1.0)

modelo.fit(Xc_train, Xk_train, y_train)

y_pred = modelo.predict(Xc_test, Xk_test)

avaliar(y_test, y_pred)