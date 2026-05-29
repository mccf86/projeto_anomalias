# ==========================================
# DASHBOARD INDUSTRIAL (FINAL ESTÁVEL)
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

print("Shape original:", df.shape)

# ==========================================
# 2. TRATAMENTO DE DADOS
# ==========================================

# Converter sensores para número
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ✅ DATA (forma segura e funcional)
df[0] = pd.to_datetime(df[0], errors='coerce', dayfirst=True)

# Remover linhas inválidas
df = df.dropna()

print("Shape após limpeza:", df.shape)

# Proteção
if df.shape[0] == 0:
    raise ValueError("Dataset vazio após limpeza. Verifique seu CSV.")

# ==========================================
# 3. SEPARAÇÃO
# ==========================================

tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

# Pegando apenas 3 sensores
X = sensores.iloc[:, :3]

# ==========================================
# 4. NORMALIZAÇÃO
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 5. MODELO
# ==========================================

model = IsolationForest(
    contamination=0.03,
    random_state=42
)

pred = model.fit_predict(X_scaled)
score = model.decision_function(X_scaled)

# ==========================================
# 6. RESULTADO
# ==========================================

resultado = X.copy()
resultado['Anomalia'] = pred
resultado['Score'] = score

anomalias = resultado[resultado['Anomalia'] == -1]

print("Quantidade de anomalias:", len(anomalias))

# ==========================================
# 7. VISUALIZAÇÃO
# ==========================================

plt.figure(figsize=(14, 10))

cores = ['blue', 'green', 'orange']
nomes = ['Vibração', 'Temperatura', 'Corrente']

for i in range(3):
    plt.subplot(3, 1, i+1)

    plt.plot(tempo, X.iloc[:, i], color=cores[i])

    plt.scatter(
        tempo.loc[anomalias.index],
        X.iloc[:, i].loc[anomalias.index],
        color='red',
        label='Anomalia'
    )

    plt.title(f"{nomes[i]} do Motor")
    plt.grid(alpha=0.3)
    plt.legend()

plt.tight_layout()
plt.show()

# ==========================================
# 8. EXPORTAR ANOMALIAS
# ==========================================

anomalias.to_csv("anomalias_detectadas.csv", index=False)