#PIP INSTALL PANDAS KAGGLEHUB SCIKIT-LEARN
import os
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder



#BAIXA E CARREGA O DATASET PRINCIPAL.
def carregar_dados():

    path = kagglehub.dataset_download(
        "sergionefedov/fraud-detection-1m-transactions-7-fraud-types"
    )

    print("Arquivos encontrados:", os.listdir(path))

    csv_path = os.path.join(path, "transactions.csv")
    df = pd.read_csv(csv_path)

    print("\nPrimeiras linhas:")
    print(df.head())

    return df



#LIMPA E PREPARA OS DADOS PARA TREINAMENTO.
def preparar_dados(df):

    if "fraud_pattern" in df.columns:
        df["fraud_pattern"] = df["fraud_pattern"].fillna("No Fraud")

    df = df.dropna()

    print("\nDistribuição das classes:")
    print(df["is_fraud"].value_counts())

    colunas_remover = [
        "transaction_id",
        "account_id",
        "timestamp"  # já existe hour_of_day e day_of_week
    ]

    df = df.drop(
        columns=[col for col in colunas_remover if col in df.columns]
    )

    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    return X, y



#DIVIDE OS DADOS EM TREINO E TESTE ANTES DE QUALQUER CODIFICAÇÃO PARA EVITAR DATA LEAKAGE.
def dividir_dados(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )



#CODIFICA AS COLUNAS CATEGÓRICAS APENAS COM OS DADOS DE TREINO PARA EVITAR DATA LEAKAGE.
def codificar_colunas(X_train, X_test):

    colunas_texto = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    encoders = {}

    for coluna in colunas_texto:
        encoder = LabelEncoder()

        X_train[coluna] = encoder.fit_transform(
            X_train[coluna].astype(str)
        )

        valores_teste = X_test[coluna].astype(str)

        valores_desconhecidos = ~valores_teste.isin(encoder.classes_)

        if valores_desconhecidos.any():
            encoder.classes_ = list(encoder.classes_) + ["<UNKNOWN>"]
            valores_teste = valores_teste.where(
                ~valores_desconhecidos,
                "<UNKNOWN>"
            )

        X_test[coluna] = encoder.transform(valores_teste)

        encoders[coluna] = encoder

    return X_train, X_test, encoders



#TREINA O MODELO DE GAUSSIAN NAIVE BAYES.
def treinar_modelo(X_train, y_train):

    model = GaussianNB()
    model.fit(X_train, y_train)

    return model



#MOSTRA AS MÉTRICAS DO MODELO.
def avaliar_modelo(model, X_test, y_test):
    """Mostra as métricas do modelo."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAcurácia do modelo: {accuracy:.4f}")

    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred))

    print("\nMatriz de confusão:")
    print(confusion_matrix(y_test, y_pred))

    # Validação extra
    total_fraudes = (y_test == 1).sum()
    fraudes_detectadas = ((y_test == 1) & (y_pred == 1)).sum()
    fraudes_perdidas = ((y_test == 1) & (y_pred == 0)).sum()

    print("\nValidação extra:")
    print(f"Total de fraudes reais: {total_fraudes}")
    print(f"Fraudes detectadas: {fraudes_detectadas}")
    print(f"Fraudes não detectadas: {fraudes_perdidas}")

    taxa_deteccao = fraudes_detectadas / total_fraudes * 100
    print(f"Taxa de detecção de fraude: {taxa_deteccao:.2f}%")



#FLUXO PRINCIPAL
df = carregar_dados()

X, y = preparar_dados(df)

X_train, X_test, y_train, y_test = dividir_dados(X, y)

X_train, X_test, encoders = codificar_colunas(X_train, X_test)

print("\nTipos das colunas após codificação:")
print(X_train.dtypes)

modelo = treinar_modelo(X_train, y_train)

avaliar_modelo(modelo, X_test, y_test)