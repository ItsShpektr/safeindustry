# SafeIndustry · Predictor de fallas a 7 días

Prototipo de la Evaluación 4 (Aplicaciones de Inteligencia Artificial, INACAP).
Un modelo XGBClassifier predice si un equipo fallará en los próximos 7 días y con qué probabilidad.

## Archivos

| Archivo | Qué es |
| --- | --- |
| `app.py` | Interfaz web (Streamlit) |
| `prediccion.py` | Carga el modelo y prepara los datos con el mismo formato del entrenamiento |
| `modelo_safeindustry.joblib` | Modelo entrenado y orden de columnas |
| `metadatos_modelo.json` | Columnas, tipos, rangos, umbral, métricas y versiones |
| `crear_metadatos.py` | Genera `metadatos_modelo.json` desde el modelo y el Excel |
| `SafeIndustry.xlsx` | Dataset (1.200 registros) |
| `requirements.txt` | Librerías necesarias |

## Cómo ejecutarla

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501. Se ingresan temperatura, vibración, horas de operación,
días desde la última mantención y presión, y la app entrega Sí/No falla, la probabilidad y el nivel de riesgo.

## Resultados (datos de prueba, umbral 0,5)

Recall 36,8 % · Precisión 70,0 % · ROC-AUC 0,81 · Accuracy 87,5 %
