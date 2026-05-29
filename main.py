# ==========================================
# MANUTENÇÃO PREDITIVA - MOTOR INDUSTRIAL
# SKAB + ISOLATION FOREST (VERSÃO FINAL)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ==========================================
# 1. CARREGAR DADOS
# ==========================================

df = pd.read_csv("0.csv", sep=';', header=None)

# Garantir índices numéricos
df.columns = range(df.shape[1])

# Converter sensores para número
for col in df.columns[1:]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Converter tempo
df[0] = pd.to_datetime(df[0], errors='coerce')

# Remover linhas inválidas (CRUCIAL)
df = df.dropna()

# Separar tempo e sensores
tempo = df.iloc[:, 0]
sensores = df.iloc[:, 1:]

print("\n=== DADOS CARREGADOS ===")
print("Amostras:", len(df))
print("Sensores:", sensores.shape[1])

# ==========================================
# 2. SELECIONAR VARIÁVEIS (SIMULAÇÃO)
# ==========================================

# Simulação industrial:
vibracao = sensores.iloc[:, 0]
temperatura = sensores.iloc[:, 1]
corrente = sensores.iloc[:, 2]

X = pd.DataFrame({
    'Vibração': vibracao,
    'Temperatura': temperatura,
    'Corrente': corrente
})

# ==========================================
# 3. NORMALIZAÇÃO
# ==========================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4. TREINAMENTO
# ==========================================

model = IsolationForest(contamination=0.03, random_state=42)
model.fit(X_scaled)

print("\n=== MODELO TREINADO ===")

# ==========================================
# 5. DETECÇÃO DE ANOMALIAS
# ==========================================

pred = model.predict(X_scaled)

resultado = X.copy()
resultado['Anomalia'] = pred

anomalias = resultado[resultado['Anomalia'] == -1]

print("\n=== RESULTADO ===")
print(resultado['Anomalia'].value_counts())

# ==========================================
# 6. VISUALIZAÇÃO PROFISSIONAL
# ==========================================

plt.figure(figsize=(12,10))

# -------- Vibração --------
plt.subplot(3,1,1)
plt.plot(tempo, vibracao, linewidth=1)
plt.scatter(tempo.iloc[anomalias.index],
            vibracao.loc[anomalias.index],
            color='red')
plt.title("Vibração do Motor (valores relativos)")
plt.ylabel("Amplitude")
plt.xticks(rotation=45)

# -------- Temperatura --------
plt.subplot(3,1,2)
plt.plot(tempo, temperatura, linewidth=1)
plt.scatter(tempo.iloc[anomalias.index],
            temperatura.loc[anomalias.index],
            color='red')
plt.title("Temperatura do Motor (valores relativos)")
plt.ylabel("Amplitude")
plt.xticks(rotation=45)

# -------- Corrente --------
plt.subplot(3,1,3)
plt.plot(tempo, corrente, linewidth=1)
plt.scatter(tempo.iloc[anomalias.index],
            corrente.loc[anomalias.index],
            color='red')
plt.title("Corrente Elétrica do Motor (valores relativos)")
plt.xlabel("Tempo")
plt.ylabel("Amplitude")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# ==========================================
# 7. RESULTADO FINAL
# ==========================================

total = len(resultado)
anomalias_detectadas = (resultado['Anomalia'] == -1).sum()

print("\n===================================")
print(f"Total de leituras: {total}")
print(f"Anomalias detectadas: {anomalias_detectadas}")
print("===================================")