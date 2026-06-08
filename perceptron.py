# PIP INSTALL PANDAS KAGGLEHUB SCIKIT-LEARN NUMPY
import numpy as np
import pandas as pd
import kagglehub 
from kagglehub import KaggleDatasetAdapter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix



# CLASSE PERCEPTRON
class Perceptron:
    def __init__(self, eta=0.01, n_iter=20):
        self.eta = eta
        self.n_iter = n_iter

    def fit(self, X, y):

        self.w_ = np.zeros(1 + X.shape[1])
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
            if errors == 0: break
        return self

    def net_input(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def predict(self, X):
        return np.where(self.net_input(X) >= 0.0, 1, -1)



#PREPARAÇÃO DOS DADOS
print("Carregando dataset...")
file_path = "transactions.csv"
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "sergionefedov/fraud-detection-1m-transactions-7-fraud-types",
    file_path
)



#REMOÇÃO DE COLUNAS IRRELEVANTES OU QUE CAUSAM VAZAMENTO (DATA LEAKAGE)
cols_to_drop = ["transaction_id", "account_id", "timestamp", "fraud_pattern"]
X = df.drop(columns=["is_fraud"] + [c for c in cols_to_drop if c in df.columns])



#TRATAMENTO DO ALVO (0/1 PARA -1/1)
y = df["is_fraud"].replace({0: -1, 1: 1})



#CONVERSÃO DE VARIÁVEIS CATEGÓRICAS (ONE-HOT ENCODING)
X = pd.get_dummies(X, drop_first=True)



#DIVISÃO TREINO/TESTE COM ESTRATIFICAÇÃO
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



#NORMALIZAÇÃO (ESSENCIAL PARA O PERCEPTRON)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



#TREINAMENTO E AVALIAÇÃO
print(f"Treinando Perceptron em {X_train.shape[1]} colunas...")
ppn = Perceptron(eta=0.01, n_iter=15)
ppn.fit(X_train, y_train.values)



#PREVISÃO
y_pred = ppn.predict(X_test)

print("\n" + "="*30)
print("RESULTADOS REAIS")
print("="*30)



#O RELATÓRIO DE CLASSIFICAÇÃO MOSTRA PRECISÃO E RECALL (CRUCIAL PARA FRAUDE)
print(classification_report(y_test, y_pred, target_names=['Legítima', 'Fraude']))

print("Matriz de Confusão:")
print(confusion_matrix(y_test, y_pred))

print("\nErros por época:", ppn.errors_)