"""LogistiX · Prototipo 2: predicción de entrega atrasada.

Ejecutar: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="LogistiX · Entregas atrasadas", page_icon="🚚", layout="centered")

st.markdown(
    """
    <style>
      .block-container {max-width: 760px; padding-top: 2rem;}
      .hero {background: linear-gradient(135deg, #0f2a44 0%, #1d4e89 100%); color: #fff;
             padding: 1.4rem 1.6rem; border-radius: 14px; margin-bottom: 1.4rem;}
      .hero h1 {font-size: 1.6rem; margin: 0; color: #fff;}
      .hero p {margin: .3rem 0 0; opacity: .85;}
      .resultado {padding: 1.2rem 1.4rem; border-radius: 12px; margin-top: 1rem; border: 1px solid;}
      .si {background: #fdecec; border-color: #e5484d; color: #8a1c1f;}
      .no {background: #e9f7ef; border-color: #30a46c; color: #13532f;}
      .duda {background: #fff7e0; border-color: #f5a524; color: #6b4300;}
      .resultado h2 {margin: 0 0 .2rem; font-size: 1.35rem; color: inherit;}
      .resultado p {margin: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """<div class="hero"><h1>🚚 LogistiX · Predicción de entregas atrasadas</h1>
    <p>Prototipo 2 · Pipeline scikit-learn + XGBoost entrenado con el historial de pedidos</p></div>""",
    unsafe_allow_html=True,
)


@st.cache_resource
def cargar_modelo():
    return joblib.load(BASE / "modelo_atraso_logistix.joblib")


@st.cache_resource
def cargar_metadata():
    return json.loads((BASE / "metadata_modelo.json").read_text(encoding="utf-8"))


modelo = cargar_modelo()
meta = cargar_metadata()
rangos = meta["rangos_numericos"]
umbral = meta["umbral_decision"]
# Modelo débil (AUC ~0.65): cerca del umbral no se da un Sí/No firme.
MARGEN = 0.075

ETIQUETAS = {
    "distancia_km": "Distancia (km)",
    "carga_bodega_pct": "Carga de bodega (%)",
    "tiempo_picking_min": "Tiempo de picking (min)",
}

with st.form("pedido"):
    st.subheader("Datos del pedido")
    valores = {}
    for col in meta["columnas_numericas"]:
        r = rangos[col]
        # Sin min/max en el widget: se permite salir del rango para poder avisarlo.
        valores[col] = st.number_input(
            f"{ETIQUETAS.get(col, col)} · rango entrenamiento {r['min']:g}–{r['max']:g}",
            value=float(round((r["min"] + r["max"]) / 2, 1)), step=0.1, format="%.1f",
        )
    valores["prioridad"] = st.radio("Prioridad", meta["categorias_prioridad"], index=0, horizontal=True)
    enviado = st.form_submit_button("Predecir entrega", type="primary", use_container_width=True)

if enviado:
    fuera = [c for c in rangos if not rangos[c]["min"] <= valores[c] <= rangos[c]["max"]]
    for c in fuera:
        st.warning(
            f"⚠️ {ETIQUETAS.get(c, c)} = {valores[c]:g} está fuera del rango de entrenamiento "
            f"({rangos[c]['min']:g}–{rangos[c]['max']:g}). La predicción puede ser poco confiable."
        )

    pedido = pd.DataFrame([valores], columns=meta["columnas_entrada"])
    prob = float(modelo.predict_proba(pedido)[0][1])
    if abs(prob - umbral) < MARGEN:
        clase, titulo = "duda", "🤔 Riesgo moderado: el modelo no puede asegurarlo"
    elif prob >= umbral:
        clase, titulo = "si", "⚠️ Sí habrá entrega atrasada"
    else:
        clase, titulo = "no", "✅ No habrá entrega atrasada"
    st.markdown(
        f"""<div class="resultado {clase}"><h2>{titulo}</h2>
        <p>Probabilidad de atraso: <b>{prob:.1%}</b></p></div>""",
        unsafe_allow_html=True,
    )
    st.progress(prob, text=f"Riesgo de atraso: {prob:.1%}")

m = meta["metricas_test"]
st.caption(
    f"Umbral de decisión: {umbral:.1%} (zona de riesgo moderado: {umbral - MARGEN:.1%}–{umbral + MARGEN:.1%}) · Métricas en test: ROC-AUC {m['roc_auc']:.3f}, "
    f"accuracy {m['accuracy']:.1%}, F1 {m['f1']:.3f}."
)
