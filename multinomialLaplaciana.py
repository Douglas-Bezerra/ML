# PIP INSTALL KAGGLEHUB PANDAS SCIKIT-LEARN

import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix



# 1. CARREGAR DADOS

def carregar_dados():

    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "uciml/breast-cancer-wisconsin-data",
        "data.csv"
    )

    print("\nColunas do dataset:")
    print(df.columns.tolist())

    print("\nPrimeiras linhas:")
    print(df.head())

    return df



# 2. PREPARAÇÃO DOS DADOS

def preparar_dados(df):

    # Remover ID (não agrega valor)
    df = df.drop("id", axis=1)

    # Remover coluna vazia se existir
    if "Unnamed: 32" in df.columns:
        df = df.drop("Unnamed: 32", axis=1)

    # Converter diagnóstico:
    # M = maligno (1)
    # B = benigno (0)
    df["diagnosis"] = df["diagnosis"].map({
        "M": 1,
        "B": 0
    })

    print("\nDistribuição das classes:")
    print(df["diagnosis"].value_counts())

    # Features e target
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    return X, y



# 3. DIVISÃO TREINO/TESTE

def dividir_dados(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )



# 4. NORMALIZAÇÃO

def normalizar_dados(X_train, X_test):

    scaler = MinMaxScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler



# 5. TREINAMENTO (LAPLACE)

def treinar_modelo(X_train, y_train):

    # 🔥 SUAVIZAÇÃO LAPLACIANA
    modelo = MultinomialNB(alpha=1)  # alpha=1.0 é o valor padrão para suavização Laplaciana

    modelo.fit(X_train, y_train)

    return modelo



# 6. AVALIAÇÃO COMPLETA

def avaliar_modelo(modelo, X_test, y_test):

    y_pred = modelo.predict(X_test)

    print(f"\nAcurácia: {accuracy_score(y_test, y_pred):.4f}")

    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred))

    print("\nMatriz de Confusão:")
    print(confusion_matrix(y_test, y_pred))

    # FOCO MÉDICO: câncer maligno (classe 1)
    total_malignos = (y_test == 1).sum()
    detectados = ((y_test == 1) & (y_pred == 1)).sum()
    perdidos = ((y_test == 1) & (y_pred == 0)).sum()

    print("\nAnálise de desempenho para câncer maligno:")
    print(f"Total de casos malignos: {total_malignos}")
    print(f"Detectados corretamente: {detectados}")
    print(f"Não detectados (ERRO GRAVE): {perdidos}")

    taxa_detec = (detectados / total_malignos) * 100
    print(f"Taxa de detecção: {taxa_detec:.2f}%")



# 7. EXECUÇÃO

df = carregar_dados()

X, y = preparar_dados(df)

X_train, X_test, y_train, y_test = dividir_dados(X, y)

X_train, X_test, scaler = normalizar_dados(X_train, X_test)

modelo = treinar_modelo(X_train, y_train)

avaliar_modelo(modelo, X_test, y_test)