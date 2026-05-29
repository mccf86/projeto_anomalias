# ==========================================
# COMPARAÇÃO: SEM JANELA vs COM JANELA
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

for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df[0] = pd.to_datetime(df[0], errors='coerce')
df = df.dropna()

tempo = df.iloc[:, 0]
sensor = df.iloc[:, 1]  # usar 1 sensor

# ==========================================
# 2. MODELO SEM JANELA
# ==========================================

X1 = sensor.values.reshape(-1,1)

scaler1 = StandardScaler()
X1_scaled = scaler1.fit_transform(X1)

model1 = IsolationForest(contamination=0.03, random_state=42)
model1.fit(X1_scaled)

pred1 = model1.predict(X1_scaled)

# ==========================================
# 3. MODELO COM JANELA TEMPORAL
# ==========================================

window_size = 30

X_window = []

for i in range(len(sensor) - window_size):
    janela = sensor.iloc[i:i+window_size].values
    X_window.append(janela)

X_window = np.array(X_window)

scaler2 = StandardScaler()
X2_scaled = scaler2.fit_transform(X_window)

model2 = IsolationForest(contamination=0.03, random_state=42)
model2.fit(X2_scaled)

pred2 = model2.predict(X2_scaled)

# alinhar tamanho
pred2_full = np.ones(len(sensor))
pred2_full[window_size:] = pred2

# ==========================================
# 4. GRÁFICOS COMPARATIVOS
# ==========================================

plt.figure(figsize=(14,10))

# -------- SEM JANELA --------
plt.subplot(2,1,1)
plt.plot(tempo, sensor, label='Sensor', color='blue')

anom1 = np.where(pred1 == -1)[0]

plt.scatter(tempo.iloc[anom1],
            sensor.iloc[anom1],
            color='red')

plt.title("Sem Janela Temporal (ponto a ponto)")
plt.ylabel("Valor")
plt.xticks(rotation=45)

# -------- COM JANELA --------
plt.subplot(2,1,2)
plt.plot(tempo, sensor, label='Sensor', color='green')

anom2 = np.where(pred2_full == -1)[0]

plt.scatter(tempo.iloc[anom2],
            sensor.iloc[anom2],
            color='red')

plt.title(f"Com Janela Temporal (tamanho = {window_size})")
plt.xlabel("Tempo")
plt.ylabel("Valor")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# ==========================================
# 5. RESULTADO
# ==========================================

print("\n=== COMPARAÇÃO ===")
print("Sem janela - anomalias:", (pred1 == -1).sum())
print("Com janela - anomalias:", (pred2_full == -1).sum())