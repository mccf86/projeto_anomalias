# ==========================================
# DASHBOARD INDUSTRIAL (COM CLASSIFICAÇÃO DE FALHAS)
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

# Data (forma estável)
df[0] = pd.to_datetime(df[0], errors='coerce', dayfirst=True)

# Remover inválidos
df = df.dropna()

print("Shape após limpeza:", df.shape)

if df.shape[0] == 0:
    raise ValueError("Dataset vazio após limpeza.")

# ==========================================
# 3. SEPARAÇÃO
# ==========================================

tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

X = sensores.iloc[:, :3]

# ==========================================
# 4. NORMALIZAÇÃO
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 5. MODELO DE ANOMALIA
# ==========================================

model = IsolationForest(
    contamination=0.03,
    random_state=42
)

pred = model.fit_predict(X_scaled)
score = model.decision_function(X_scaled)

# ==========================================
# 6. CLASSIFICAÇÃO DE FALHAS
# ==========================================

def classificar_falha(row):
    vib = row.iloc[0]
    temp = row.iloc[1]
    corr = row.iloc[2]

    # Regras simples (ajustáveis)
    if vib > 2 and temp < 1:
        return "Desbalanceamento"

    elif temp > 2 and vib < 1:
        return "Sobreaquecimento"

    elif corr > 2:
        return "Sobrecarga"

    elif vib > 1.5 and temp > 1.5:
        return "Desgaste mecânico"

    else:
        return "Indefinido"

# ==========================================
# 7. RESULTADO
# ==========================================

resultado = X.copy()
resultado['Anomalia'] = pred
resultado['Score'] = score

anomalias = resultado[resultado['Anomalia'] == -1].copy()

# Aplicar classificação
anomalias['Falha'] = anomalias.apply(classificar_falha, axis=1)

print("Quantidade de anomalias:", len(anomalias))

print("\nTipos de falha detectados:")
print(anomalias['Falha'].value_counts())

# ==========================================
# 8. VISUALIZAÇÃO
# ==========================================

plt.figure(figsize=(14, 10))

cores = ['blue', 'green', 'orange']
nomes = ['Vibração', 'Temperatura', 'Corrente']

for i in range(3):
    plt.subplot(3, 1, i+1)

    plt.plot(tempo, X.iloc[:, i], color=cores[i])

    # Plot das anomalias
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
# 9. EXPORTAR RESULTADO
# ==========================================

anomalias.to_csv("anomalias_classificadas.csv", index=False)