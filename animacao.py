import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# =========================
# CARREGAR DADOS
# =========================
df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])

for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna()

sensores = df.iloc[:, 1:]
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

sensor = X.iloc[:, 0]

# =========================
# ANIMAÇÃO MANUAL (FUNCIONA)
# =========================
plt.figure(figsize=(10,5))

for i in range(50, len(sensor), 10):
    plt.clf()

    plt.plot(sensor[:i], color='blue')

    anom = resultado.iloc[:i]
    anom = anom[anom['Anomalia'] == -1]

    plt.scatter(anom.index,
                sensor.loc[anom.index],
                color='red')

    plt.title("Monitoramento em Tempo Real (Simulado)")
    plt.xlabel("Tempo")
    plt.ylabel("Sensor")

    plt.pause(0.05)

plt.show()