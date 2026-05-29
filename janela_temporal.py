# ==========================================
# DETECÇÃO DE ANOMALIAS COM JANELA TEMPORAL
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ==========================================
# 1. CARREGAR DADOS
# ==========================================

df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])

# Converter dados
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df[0] = pd.to_datetime(df[0], errors='coerce')
df = df.dropna()

tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

# Usar 1 sensor (ex: vibração)
sensor = sensores.iloc[:, 0]

# ==========================================
# 2. CRIAR JANELA TEMPORAL
# ==========================================

window_size = 30  # 🔥 tamanho da janela (ajustável)

X_window = []

for i in range(len(sensor) - window_size):
    janela = sensor.iloc[i:i+window_size].values
    X_window.append(janela)

X_window = np.array(X_window)

print("\nFormato com janela temporal:", X_window.shape)

# ==========================================
# 3. NORMALIZAÇÃO
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_window)

# ==========================================
# 4. TREINAMENTO
# ==========================================

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X_scaled)

# ==========================================
# 5. DETECÇÃO
# ==========================================

pred = model.predict(X_scaled)

# Ajustar tamanho para alinhar com tempo original
pred_full = np.ones(len(sensor))
pred_full[window_size:] = pred

# ==========================================
# 6. VISUALIZAÇÃO
# ==========================================

plt.figure(figsize=(12,6))

plt.plot(tempo, sensor, label='Sensor')

anomalias = np.where(pred_full == -1)[0]

plt.scatter(tempo.iloc[anomalias],
            sensor.iloc[anomalias],
            color='red', label='Anomalias')

plt.title("Detecção com Janela Temporal")
plt.xlabel("Tempo")
plt.ylabel("Valor do Sensor")
plt.legend()

plt.show()

# ==========================================
# 7. RESULTADO
# ==========================================

total = len(pred_full)
anomalias_detectadas = (pred_full == -1).sum()

print("\n===================================")
print(f"Total de pontos: {total}")
print(f"Anomalias detectadas: {anomalias_detectadas}")
print("===================================")