"""Lógica de predicción de SafeIndustry (separada de la interfaz).

Se mantiene aparte de app.py para poder probarla sin Streamlit y para que
la interfaz use EXACTAMENTE el mismo formato de datos del entrenamiento.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).parent
RUTA_MODELO = BASE / "modelo_safeindustry.joblib"
RUTA_META = BASE / "metadatos_modelo.json"


def cargar_artefactos(ruta_modelo=RUTA_MODELO, ruta_meta=RUTA_META):
    """Carga el modelo entrenado y sus metadatos.

    Acepta dos formatos del .joblib: el modelo (o Pipeline) directo, o un
    diccionario {"modelo": ..., "columnas": [...]} como el del cuaderno de Colab.
    """
    objeto = joblib.load(ruta_modelo)
    modelo = objeto["modelo"] if isinstance(objeto, dict) else objeto
    with open(ruta_meta, encoding="utf-8") as f:
        meta = json.load(f)
    if isinstance(objeto, dict) and list(objeto.get("columnas", meta["features"])) != list(meta["features"]):
        raise ValueError("Las columnas del modelo no coinciden con las de metadatos_modelo.json")
    return modelo, meta


def construir_entrada(valores: dict, meta: dict) -> pd.DataFrame:
    """Convierte lo ingresado por el usuario al MISMO formato del entrenamiento:
    mismas columnas, mismo orden y mismos tipos de dato."""
    faltantes = [c for c in meta["features"] if c not in valores]
    if faltantes:
        raise ValueError(f"Faltan variables: {faltantes}")
    df = pd.DataFrame([valores])[meta["features"]]  # fija el orden de columnas
    return df.astype(meta["dtypes"])  # fija los tipos (float64 / int64)


def advertencias_de_rango(valores: dict, meta: dict) -> list:
    """Avisa si un valor está fuera del rango visto en el entrenamiento
    (el modelo extrapola mal fuera de ese rango)."""
    avisos = []
    for col, (mn, mx) in meta["rangos"].items():
        v = valores[col]
        if v < mn or v > mx:
            avisos.append(
                f"{col} = {v} está fuera del rango de entrenamiento ({mn} a {mx}); "
                "la predicción puede ser poco confiable."
            )
    return avisos


def predecir(modelo, meta: dict, valores: dict) -> dict:
    """Devuelve la clase (Sí/No), la probabilidad de falla y un nivel de riesgo."""
    entrada = construir_entrada(valores, meta)
    prob = float(modelo.predict_proba(entrada)[0][1])
    umbral = meta["umbral"]
    falla = prob >= umbral
    if prob >= umbral:
        nivel = "Alto"
    elif prob >= 0.30:
        nivel = "Medio"
    else:
        nivel = "Bajo"
    return {"probabilidad": prob, "falla": bool(falla), "nivel": nivel, "entrada": entrada}
