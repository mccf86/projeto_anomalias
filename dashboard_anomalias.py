# ==========================================
# DASHBOARD DE ANOMALIAS - MOTOR INDUSTRIAL
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


# =========================
# 1. CARREGAMENTO DOS DADOS
# =========================
df = pd.read_csv("0.csv", sep=';', header=None)
df.columns = range(df.shape[1])


# =========================
# 2. LIMPEZA DOS DADOS
# =========================
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df[0] = pd.to_datetime(df[0], errors='coerce')
df = df.dropna()


# =========================
# 3. SEPARAÇÃO DAS VARIÁVEIS
# =========================
tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

# Selecionando 3 sensores
X = sensores.iloc[:, :3]


# =========================
# 4. NORMALIZAÇÃO
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =========================
# 5. TREINAMENTO DO MODELO
# =========================
model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X_scaled)


# =========================
# 6. DETECÇÃO DE ANOMALIAS
# =========================
pred = model.predict(X_scaled)

# Score de anomalia
scores = model.decision_function(X_scaled)


# =========================
# 7. ORGANIZAÇÃO DOS RESULTADOS
# =========================
resultado = X.copy()
resultado['Anomalia'] = pred
resultado['Score'] = scores

anomalias = resultado[resultado['Anomalia'] == -1]

print("\n===== RESULTADOS =====")
print("Total de pontos:", len(pred))
print("Anomalias detectadas:", sum(pred == -1))


# =========================
# 8. DASHBOARD PRINCIPAL
# =========================
plt.figure(figsize=(14,10))

cores = ['blue', 'green', 'orange']
nomes = ['Vibração', 'Temperatura', 'Corrente']

for i in range(3):
    plt.subplot(3,1,i+1)

    plt.plot(tempo, X.iloc[:, i], color=cores[i])
    plt.scatter(tempo.iloc[anomalias.index],
                X.iloc[:, i].loc[anomalias.index],
                color='red')

    plt.title(f"{nomes[i]} do Motor")
    plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# =========================
# 9. GRÁFICO DE SCORE (INTELIGÊNCIA DO MODELO)
# =========================
plt.figure(figsize=(14,5))

plt.plot(tempo, scores, color='purple', label='Score de Anomalia')

# Threshold automático baseado no contamination
threshold = sorted(scores)[int(len(scores)*0.03)]

plt.axhline(y=threshold, color='red', linestyle='--', label='Threshold')

# Destacar anomalias
plt.scatter(tempo.iloc[anomalias.index],
            scores[anomalias.index],
            color='red',
            label='Anomalias')

plt.title("Score de Anomalia - Isolation Forest")
plt.legend()
plt.grid(alpha=0.3)

plt.show()