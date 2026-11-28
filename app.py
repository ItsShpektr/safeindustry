"""Interfaz web de SafeIndustry: predictor de fallas a 7 días.

Ejecutar:  streamlit run app.py
"""
import streamlit as st

from prediccion import (advertencias_de_rango, cargar_artefactos, predecir)

st.set_page_config(page_title="SafeIndustry · Predictor de fallas", page_icon="🛠️", layout="centered")


@st.cache_resource  # el modelo se carga una sola vez, no en cada clic
def _cargar():
    return cargar_artefactos()


try:
    modelo, meta = _cargar()
except FileNotFoundError:
    st.error(
        "No se encontró el modelo. Ejecuta primero el notebook de Colab y copia "
        "`modelo_safeindustry.joblib` y `metadatos_modelo.json` junto a este archivo."
    )
    st.stop()

st.title("🛠️ SafeIndustry · Predictor de fallas")
st.caption("Prototipo: estima si un equipo fallará en los próximos 7 días según sus condiciones de operación.")

# Valores iniciales = promedio del entrenamiento
medias = meta["medias"]

with st.form("formulario"):
    c1, c2 = st.columns(2)
    temperatura = c1.number_input("Temperatura (°C)", 0.0, 200.0, float(round(medias["temperatura_c"], 1)), 0.1)
    vibracion = c2.number_input("Vibración (mm/s)", 0.0, 30.0, float(round(medias["vibracion_mm_s"], 2)), 0.01)
    horas = c1.number_input("Horas de operación", 0, 100000, int(round(medias["horas_operacion"])), 10)
    dias = c2.number_input("Días desde la última mantención", 0, 1000, int(round(medias["dias_desde_mantencion"])), 1)
    presion = c1.number_input("Presión (bar)", 0.0, 30.0, float(round(medias["presion_bar"], 2)), 0.01)
    enviar = st.form_submit_button("Predecir falla", use_container_width=True, type="primary")

if enviar:
    valores = {
        "temperatura_c": temperatura,
        "vibracion_mm_s": vibracion,
        "horas_operacion": horas,
        "dias_desde_mantencion": dias,
        "presion_bar": presion,
    }
    for aviso in advertencias_de_rango(valores, meta):
        st.warning(aviso)

    r = predecir(modelo, meta, valores)
    st.divider()
    if r["falla"]:
        st.error(f"⚠️ **Se predice FALLA en los próximos 7 días** · riesgo {r['nivel']}")
    else:
        st.success(f"✅ **No se predice falla en los próximos 7 días** · riesgo {r['nivel']}")
    st.metric("Probabilidad de falla", f"{r['probabilidad']:.1%}")
    st.progress(min(max(r["probabilidad"], 0.0), 1.0))
    with st.expander("Datos enviados al modelo"):
        st.dataframe(r["entrada"], hide_index=True)

with st.sidebar:
    st.subheader("Sobre el modelo")
    st.write(f"Algoritmo: XGBClassifier (v{meta['versiones']['xgboost']})")
    st.write(f"Entrenado: {meta['fecha_entrenamiento']}")
    m = meta["metricas_test"]
    st.write(f"Recall (fallas detectadas): **{m['recall']:.0%}**")
    st.write(f"Precisión: **{m['precision']:.0%}**")
    st.write(f"ROC-AUC: **{m['roc_auc']:.2f}**")
    if meta.get("compensa_desbalance"):
        st.caption("La probabilidad es referencial: el modelo se entrenó compensando el desbalance de clases.")
    else:
        st.caption("Con pocas fallas en los datos, el modelo es cauteloso: un riesgo Medio (30 % o más) también merece atención.")
