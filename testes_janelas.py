# ==========================================
# TESTE DE DIFERENTES TAMANHOS DE JANELA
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
sensor = df.iloc[:, 1]

# ==========================================
# 2. DEFINIR JANELAS
# ==========================================

window_sizes = [10, 30, 60]  # 🔥 você pode alterar aqui

resultados = {}

# ==========================================
# 3. TESTAR CADA JANELA
# ==========================================

for w in window_sizes:

    X_window = []

    for i in range(len(sensor) - w):
        janela = sensor.iloc[i:i+w].values
        X_window.append(janela)

    X_window = np.array(X_window)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_window)

    model = IsolationForest(contamination=0.03, random_state=42)
    model.fit(X_scaled)

    pred = model.predict(X_scaled)

    pred_full = np.ones(len(sensor))
    pred_full[w:] = pred

    resultados[w] = pred_full

# ==========================================
# 4. VISUALIZAÇÃO
# ==========================================

plt.figure(figsize=(14,10))

for i, w in enumerate(window_sizes):
    plt.subplot(len(window_sizes), 1, i+1)

    plt.plot(tempo, sensor, label='Sensor')

    anom = np.where(resultados[w] == -1)[0]

    plt.scatter(tempo.iloc[anom],
                sensor.iloc[anom],
                color='red')

    plt.title(f"Janela Temporal = {w}")
    plt.ylabel("Valor")
    plt.xticks(rotation=45)

plt.xlabel("Tempo")
plt.tight_layout()
plt.show()

# ==========================================
# 5. RESULTADO
# ==========================================

print("\n=== COMPARAÇÃO DE JANELAS ===")

for w in window_sizes:
    qtd = (resultados[w] == -1).sum()
    print(f"Janela {w}: {qtd} anomalias")