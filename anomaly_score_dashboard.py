# ==========================================
# DASHBOARD INDUSTRIAL - ANOMALY SCORE
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ==========================================
# 1. CARREGAR DADOS
# ==========================================
df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])

# ==========================================
# 2. SELECIONAR FEATURES (remove primeira coluna se for tempo)
# ==========================================
X = df.iloc[:, 1:]

# ==========================================
# 3. NORMALIZAÇÃO
# ==========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4. TREINAR MODELO
# ==========================================
model = IsolationForest(
    n_estimators=100,
    contamination=0.05,  # ajuste conforme seu caso
    random_state=42
)

model.fit(X_scaled)

# ==========================================
# 5. PREDIÇÃO BINÁRIA (1 / -1)
# ==========================================
df['Anomalia'] = model.predict(X_scaled)

# ==========================================
# 6. SCORE CONTÍNUO (O MAIS IMPORTANTE)
# ==========================================
df['score'] = model.decision_function(X_scaled)

# ==========================================
# 7. VISUALIZAÇÃO PROFISSIONAL
# ==========================================
plt.figure()

# Pontos normais
plt.scatter(
    df.index[df['score'] >= 0],
    df['score'][df['score'] >= 0],
    label='Normal'
)

# Pontos anômalos
plt.scatter(
    df.index[df['score'] < 0],
    df['score'][df['score'] < 0],
    label='Anomalia'
)

# Linha de corte
plt.axhline(y=0, linestyle='--', label='Threshold')

plt.title("Detecção de Anomalias - Score (Isolation Forest)")
plt.xlabel("Tempo / Amostras")
plt.ylabel("Anomaly Score")

plt.legend()
plt.show()

# ==========================================
# 8. (OPCIONAL) SALVAR RESULTADO
# ==========================================
df.to_csv("resultado_anomalias.csv", index=False)

print("Processo concluído. Arquivo salvo como resultado_anomalias.csv")