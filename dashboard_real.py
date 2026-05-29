# ==========================================
# DASHBOARD INDUSTRIAL - TEMPO REAL
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# =========================
# CARREGAR DADOS
# =========================
df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])

# Converter dados
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df[0] = pd.to_datetime(df[0], errors='coerce')
df = df.dropna()

tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

# Selecionar 3 sensores
X = sensores.iloc[:, :3]

# =========================
# MODELO
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(contamination=0.03)
model.fit(X_scaled)

pred = model.predict(X_scaled)

resultado = X.copy()
resultado['Anomalia'] = pred

# =========================
# DASHBOARD
# =========================
plt.figure(figsize=(14,8))

cores = ['cyan', 'lime', 'orange']
nomes = ['VIBRAÇÃO', 'TEMPERATURA', 'CORRENTE']

# Loop simulando tempo real
for i in range(100, len(X), 10):

    plt.clf()

    for j in range(3):
        plt.subplot(3,1,j+1)

        plt.plot(tempo[:i], X.iloc[:i, j],
                 color=cores[j], linewidth=1)

        # anomalias até o momento
        anom = resultado.iloc[:i]
        anom = anom[anom['Anomalia'] == -1]

        plt.scatter(tempo.iloc[anom.index],
                    X.iloc[anom.index, j],
                    color='red', s=30)

        plt.title(f"{nomes[j]} - MONITORAMENTO EM TEMPO REAL",
                  color='white')
        plt.ylabel("Amplitude", color='white')

        plt.grid(alpha=0.2)
        plt.gca().set_facecolor('#111111')

        # cor dos eixos
        plt.tick_params(colors='white')

    plt.suptitle("PAINEL DE MONITORAMENTO INDUSTRIAL",
                 color='white', fontsize=16)

    plt.gcf().patch.set_facecolor('#111111')

    plt.pause(0.05)

plt.show()