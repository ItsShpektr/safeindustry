"""Genera metadatos_modelo.json a partir de modelo_safeindustry.joblib y SafeIndustry.xlsx.

Ejecutar una vez (en Colab o en tu computador) con los tres archivos en la misma carpeta:
    python crear_metadatos.py
La app usa este JSON para validar columnas, orden, tipos y rangos de los datos nuevos.
"""
import json
import platform
from datetime import datetime

import joblib
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

OBJETIVO = "falla_7_dias"
UMBRAL = 0.5

objeto = joblib.load("modelo_safeindustry.joblib")
modelo = objeto["modelo"] if isinstance(objeto, dict) else objeto

datos = pd.read_excel("SafeIndustry.xlsx")
columnas = list(objeto["columnas"]) if isinstance(objeto, dict) else [c for c in datos.columns if c != OBJETIVO]
X, y = datos[columnas], datos[OBJETIVO]

# Misma separación del entrenamiento: 80/20, estratificada, random_state=42
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

proba = modelo.predict_proba(X_test)[:, 1]
pred = (proba >= UMBRAL).astype(int)
metricas = {
    "accuracy": accuracy_score(y_test, pred),
    "precision": precision_score(y_test, pred, zero_division=0),
    "recall": recall_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "roc_auc": roc_auc_score(y_test, proba),
}

peso = modelo.get_params().get("scale_pos_weight")
meta = {
    "nombre": "SafeIndustry - falla a 7 dias",
    "objetivo": OBJETIVO,
    "features": columnas,                                              # orden exacto de columnas
    "dtypes": {c: str(X_train[c].dtype) for c in columnas},            # tipos esperados
    "rangos": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in columnas},
    "medias": {c: float(X_train[c].mean()) for c in columnas},
    "umbral": UMBRAL,
    "compensa_desbalance": peso not in (None, 1, 1.0),
    "metricas_test": {k: float(v) for k, v in metricas.items()},
    "fecha_entrenamiento": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "versiones": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                  "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
}
with open("metadatos_modelo.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("metadatos_modelo.json creado")
for k, v in metricas.items():
    print(f"{k:10s}: {v:.3f}")
