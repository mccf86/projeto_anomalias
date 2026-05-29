# ==========================================
# DASHBOARD INDUSTRIAL (CORRIGIDO V2)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ==========================================
# 1. LEITURA DOS DADOS
# ==========================================

df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])

print("Antes do tratamento:", df.shape)

# ==========================================
# 2. TRATAMENTO DE DATA (ROBUSTO)
# ==========================================

# 🔥 NÃO FORÇA FORMATO (detecta automaticamente)
df[0] = pd.to_datetime(df[0], errors='coerce', dayfirst=True)

# Mostra quantas datas viraram inválidas
print("Datas inválidas:", df[0].isna().sum())

# Remove apenas se não for tudo
df = df.dropna(subset=[0])

print("Depois do tratamento:", df.shape)

# 🚨 Proteção contra erro
if df.shape[0] == 0:
    raise ValueError("Seu dataset ficou vazio após tratar datas. Verifique o formato da coluna 0.")

# ==========================================
# 3. PREPARAÇÃO DOS DADOS
# ==========================================

features = df.columns[1:]
X = df[features]

# 🚨 Garantir que só tem número
X = X.apply(pd.to_numeric, errors='coerce')
X = X.dropna()

print("Dados para modelo:", X.shape)

if X.shape[0] == 0:
    raise ValueError("Sem dados numéricos válidos após limpeza.")

# Normalização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4. MODELO
# ==========================================

model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

df = df.loc[X.index]  # alinhar índice

df['anomaly'] = model.fit_predict(X_scaled)
df['score'] = model.decision_function(X_scaled)

# ==========================================
# 5. VISUALIZAÇÃO
# ==========================================

plt.figure(figsize=(12, 6))

normal = df[df['anomaly'] == 1]
anomaly = df[df['anomaly'] == -1]

plt.scatter(normal[0], normal['score'], label='Normal')
plt.scatter(anomaly[0], anomaly['score'], label='Anomalia')

plt.axhline(y=0, linestyle='--', label='Threshold')

plt.title("Detecção de Anomalias")
plt.xlabel("Data")
plt.ylabel("Score")
plt.legend()

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ==========================================
# 6. RESUMO
# ==========================================

print("\nResumo:")
print(df['anomaly'].value_counts())