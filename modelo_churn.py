
# -*- coding: utf-8 -*-
"""
Modelo Predictivo de Cancelación de Clientes - Telecom X
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Cargar datos
url = "https://raw.githubusercontent.com/ingridcristh/challenge2-data-science-LATAM/main/TelecomX_Data.json"
df = pd.read_json(url)

# Limpieza inicial
df = df.drop_duplicates()
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna('unknown').str.strip().str.lower()
for col in df.select_dtypes(include='number').columns:
    df[col] = df[col].fillna(df[col].median())

# Crear columna adicional
if 'monthly_bill' in df.columns:
    df['cuentas_diarias'] = df['monthly_bill'] / 30

# Eliminar columnas no predictivas
df = df.drop(columns=['customer_id'], errors='ignore')

# Codificación de variables categóricas
df_encoded = pd.get_dummies(df, drop_first=True)

# Verificar desbalance de clases
print("Distribución de clases (churn_status):")
print(df['churn_status'].value_counts(normalize=True))

# Separar variables predictoras y objetivo
X = df_encoded.drop('churn_status', axis=1)
y = df_encoded['churn_status']

# Balanceo con SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.3, random_state=42, stratify=y_resampled
)

# Normalización para modelos que lo requieren
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Modelo 1: Regresión Logística
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Evaluación
print("\nRegresión Logística:")
print(confusion_matrix(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# Modelo 2: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest:")
print(confusion_matrix(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Importancia de variables
print("\nImportancia - Regresión Logística:")
coef_df = pd.DataFrame({
    'Variable': X.columns,
    'Coeficiente': lr.coef_[0]
}).sort_values(by='Coeficiente', key=abs, ascending=False)
print(coef_df.head(10))

print("\nImportancia - Random Forest:")
importances = rf.feature_importances_
feature_df = pd.DataFrame({
    'Variable': X.columns,
    'Importancia': importances
}).sort_values(by='Importancia', ascending=False)
print(feature_df.head(10))
