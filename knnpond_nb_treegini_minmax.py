import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, accuracy_score
from scipy.stats import ttest_rel

# ==========================================
# 1. CARREGAMENTO E PREPARAÇÃO DOS DADOS (UCI)
# ==========================================
# URL oficial do arquivo original .data (separado por espaços)
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data'

# O dataset original não possui cabeçalho. Definindo o nome das 20 variáveis + Target
colunas = [
    'checking_account', 'duration_months', 'credit_history', 'purpose', 'credit_amount',
    'savings_account', 'employment_since', 'installment_rate', 'personal_status', 'other_debtors',
    'residence_since', 'property', 'age', 'other_installment_plans', 'housing',
    'existing_credits', 'job', 'num_dependents', 'telephone', 'foreign_worker', 'target'
]

df = pd.read_csv(url, sep=' ', header=None, names=colunas)

# No dataset original: 1 = Bom Pagador, 2 = Inadimplente. 
# Vamos mapear para: 0 = Bom Pagador, 1 = Inadimplente (Conforme o jargão de Machine Learning e o custo do negócio)
df['target'] = df['target'].map({1: 0, 2: 1})

# Separando variáveis preditoras (X) e a variável alvo (y)
X = df.drop('target', axis=1)
y = df['target']

# Identificando atributos numéricos contínuos e categóricos
atributos_continuos = ['duration_months', 'credit_amount', 'age']
atributos_categoricos = [col for col in X.columns if col not in atributos_continuos]

# Aplicando One-Hot Encoding nas variáveis categóricas para viabilizar o cálculo de distância do KNN
X_encoded = pd.get_dummies(X, columns=atributos_categoricos, drop_first=True)

# Aplicação da Normalização Min-Max nos atributos contínuos (Regra 1)
scaler = MinMaxScaler()
X_encoded[atributos_continuos] = scaler.fit_transform(X_encoded[atributos_continuos])

# Convertendo para array numpy para garantir compatibilidade com os modelos e validação cruzada
X_final = X_encoded.values
y_final = y.values

# ==========================================
# 2. CONFIGURAÇÃO DOS MODELOS
# ==========================================
# Função customizada para o KNN Ponderado (Regra 2)
def inverso_do_quadrado(distancias):
    return 1.0 / (distancias ** 2 + 1e-8)

modelos = {
    "KNN Ponderado": KNeighborsClassifier(n_neighbors=5, weights=inverso_do_quadrado),
    "Árvore de Decisão": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    "Naive Bayes": GaussianNB()
}


# ==========================================
# 3. AVALIAÇÃO DE DESEMPENHO E CURVAS ROC
# ==========================================
print("=== AVALIAÇÃO DE DESEMPENHO NO GERMAN CREDIT DATA ===\n")

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# Dicionário para armazenar os dados das curvas ROC de cada modelo
dados_roc = {}

for nome, modelo in modelos.items():
    y_reais = []
    y_preditos = []
    y_probabilidades = []
    
    for train_idx, test_idx in cv.split(X_final, y_final):
        X_train, X_test = X_final[train_idx], X_final[test_idx]
        y_train, y_test = y_final[train_idx], y_final[test_idx]
        
        modelo.fit(X_train, y_train)
        
        y_reais.extend(y_test)
        y_preditos.extend(modelo.predict(X_test))
        # Pegando a probabilidade da classe 1 (Inadimplente)
        y_probabilidades.extend(modelo.predict_proba(X_test)[:, 1])
        
    # Calculando as métricas numéricas
    cm = confusion_matrix(y_reais, y_preditos)
    precisao = precision_score(y_reais, y_preditos)
    recall = recall_score(y_reais, y_preditos)
    f1 = f1_score(y_reais, y_preditos)
    auc = roc_auc_score(y_reais, y_probabilidades)
    
    # Calculando os pontos da Curva ROC
    fpr, tpr, thresholds = roc_curve(y_reais, y_probabilidades)
    dados_roc[nome] = {'fpr': fpr, 'tpr': tpr, 'auc': auc}
    
    print(f"Modelo: {nome}")
    print(f"Matriz de Confusão:\n{cm}")
    print(f"Precisão: {precisao:.4f} | Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f} | ROC AUC: {auc:.4f}")
    print(f"Acurácia: {accuracy_score(y_reais, y_preditos):.4f}")
    print("-" * 65)

# ==========================================
# VISUALIZAÇÃO: PLOTANDO AS CURVAS ROC
# ==========================================
plt.figure(figsize=(10, 8))

# Plotando a curva de cada modelo armazenado
cores = ['blue', 'green', 'red']
for (nome, metricas), cor in zip(dados_roc.items(), cores):
    plt.plot(
        metricas['fpr'], 
        metricas['tpr'], 
        color=cor, 
        lw=2, 
        label=f"{nome} (AUC = {metricas['auc']:.3f})"
    )

# Plotando a linha de base (Modelo Aleatório - 50% de chance)
plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Acaso / Moeda (AUC = 0.500)')

# Configurações de estética do gráfico
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Taxa de Falsos Positivos (Aprovar Inadimplentes)', fontsize=12)
plt.ylabel('Taxa de Verdadeiros Positivos (Detectar Inadimplentes - Recall)', fontsize=12)
plt.title('Comparação de Curvas ROC - Modelos de Risco de Crédito', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)

# Exibindo o gráfico
plt.tight_layout()
plt.show()

# ==========================================
# 4. VALIDAÇÃO ESTATÍSTICA (Regra 4)
# ==========================================
print("\n=== VALIDAÇÃO ESTATÍSTICA (10-Fold CV baseado em ROC AUC) ===")
resultados_cv = {}

for nome, modelo in modelos.items():
    # Coletando a métrica em cada uma das 10 dobras independentes
    scores = cross_val_score(modelo, X_final, y_final, cv=cv, scoring='roc_auc')
    resultados_cv[nome] = scores
    print(f"{nome} -> AUC Média: {scores.mean():.4f} (Desvio Padrão: {scores.std():.4f})")

# Encontrando o modelo com maior AUC média para aplicar o Teste t de Student
melhor_modelo_nome = max(resultados_cv, key=lambda k: resultados_cv[k].mean())
outros_modelos = [m for m in modelos.keys() if m != melhor_modelo_nome]

print(f"\nAplicando Teste t de Student Pareado comparando o melhor modelo ({melhor_modelo_nome}) com os demais:")
for outro in outros_modelos:
    stat, p_value = ttest_rel(resultados_cv[melhor_modelo_nome], resultados_cv[outro])
    print(f"  • {melhor_modelo_nome} vs {outro}: Valor-p = {p_value:.5f}")
    if p_value < 0.05:
        print(f"    => Diferença estatisticamente SIGNIFICATIVA (p < 0.05).")
    else:
        print(f"    => Diferença NÃO é estatisticamente significativa.")