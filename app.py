"""LogistiX · Prototipo 2: predicción de entrega atrasada.

Ejecutar: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="LogistiX · Entregas atrasadas", page_icon="🚚", layout="wide")

# ---------------------------------------------------------------- Estilos
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
      :root {
        --ink: #1a1f2b; --muted: #5b6475; --line: #dde3ec; --primary: #1d4e89; --band: #0f2a44;
        --late: #c8373c; --late-soft: #fdecec; --late-ink: #8a1c1f;
        --ok: #278a5b; --ok-soft: #e9f7ef; --ok-ink: #13532f;
        --doubt: #d48a0c; --doubt-soft: #fff4dc; --doubt-ink: #6b4300; --track: #e9edf3;
        --f-sans: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
        --f-mono: "IBM Plex Mono", ui-monospace, Consolas, monospace;
      }
      html, body, [class*="st-"], .stMarkdown, button, input { font-family: var(--f-sans); }
      .block-container { max-width: 1080px; padding-top: 1.6rem; padding-bottom: 3rem; }
      header[data-testid="stHeader"] { background: transparent; }
      .hero { background: var(--band); color: #fff; padding: 1.5rem 1.7rem; border-radius: 14px;
              display: flex; flex-wrap: wrap; gap: .8rem 1.5rem; align-items: end; justify-content: space-between; margin-bottom: .6rem; }
      .hero h1 { font: 700 1.9rem/1.2 var(--f-sans); margin: 0; padding: 0; color: #fff; }
      .hero p { margin: .35rem 0 0; opacity: .8; color: #fff; }
      .chip { font: .76rem var(--f-mono); border: 1px solid rgba(255,255,255,.3); border-radius: 99px; padding: 4px 12px; white-space: nowrap; color: #fff; }
      .label { font: 500 .74rem var(--f-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
      .verdict { border-radius: 10px; padding: 1.05rem 1.2rem; border: 1px solid; margin-bottom: .9rem; }
      .verdict h3 { font: 700 1.3rem/1.25 var(--f-sans); margin: .2rem 0 0; padding: 0; color: inherit; }
      .verdict .label { color: inherit; opacity: .8; }
      .si { background: var(--late-soft); border-color: var(--late); color: var(--late-ink); }
      .no { background: var(--ok-soft); border-color: var(--ok); color: var(--ok-ink); }
      .duda { background: var(--doubt-soft); border-color: var(--doubt); color: var(--doubt-ink); }
      .prob { display: flex; align-items: baseline; gap: .6rem; flex-wrap: wrap; margin-bottom: .4rem; }
      .prob b { font: 600 3rem/1 var(--f-mono); color: var(--ink); }
      .prob span { color: var(--muted); }
      .warn { font-size: .9rem; border-left: 3px solid var(--doubt); background: var(--doubt-soft); color: var(--doubt-ink);
              padding: .5rem .75rem; border-radius: 0 6px 6px 0; margin: .5rem 0; }
      .note { font-size: .88rem; color: var(--muted); margin-top: .6rem; }
      .facts div { padding: .7rem 0; border-bottom: 1px solid var(--line); }
      .facts div:last-child { border-bottom: 0; }
      .facts dt { font-size: .86rem; color: var(--muted); }
      .facts dd { margin: 0; font: 600 1.35rem var(--f-mono); color: var(--ink); }
      .facts dd small { font: 400 .82rem var(--f-sans); color: var(--muted); }
      .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: .85rem; color: var(--muted); margin-top: .3rem; }
      .legend i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
      table.metricas { border-collapse: collapse; width: 100%; font-size: .94rem; margin: .4rem 0 1rem; }
      table.metricas th, table.metricas td { text-align: left; padding: 9px 12px; border-bottom: 1px solid var(--line); }
      table.metricas th { font: 500 .74rem var(--f-mono); letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
      table.metricas td.num { font-family: var(--f-mono); white-space: nowrap; }
      .chart { overflow-x: auto; }
      .chart svg { display: block; width: 100%; min-width: 480px; height: auto; }
      .pie { font-size: .82rem; color: var(--muted); border-top: 1px solid var(--line); padding-top: .9rem; margin-top: 1rem; }
      code { font-family: var(--f-mono); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- Modelo y datos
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


@st.cache_data
def distribucion_dataset():
    """Probabilidad predicha para los pedidos del Excel, para el histograma y los indicadores."""
    df = pd.read_excel(BASE / "LogistiX.xlsx")
    df["prioridad"] = df["prioridad"].astype(str).str.strip().str.capitalize()
    p = modelo.predict_proba(df[meta["columnas_entrada"]])[:, 1]
    y = df["entrega_atrasada"].to_numpy()
    zona = np.abs(p - umbral) < MARGEN
    pred = (p >= umbral).astype(int)
    return p, y, {"n": len(p), "pmin": float(p.min()), "pmax": float(p.max()),
                  "zona": float(zona.mean()), "firmes": float((pred[~zona] == y[~zona]).mean())}


ETIQUETAS = {
    "distancia_km": "Distancia (km)",
    "carga_bodega_pct": "Carga de bodega (%)",
    "tiempo_picking_min": "Tiempo de picking (min)",
}
EJEMPLOS = {
    "Lejano y urgente": (720.0, 88.0, 18.5, "Urgente"),
    "Cercano y tranquilo": (50.0, 50.0, 8.0, "Normal"),
    "Valores medios": None,  # se completa con el punto medio de cada rango
}


def pct(v, d=1):
    return f"{v * 100:.{d}f}%".replace(".", ",")


def num(v):
    return f"{v:g}".replace(".", ",")


def valores_medios():
    return tuple(float(round((rangos[c]["min"] + rangos[c]["max"]) / 2, 1)) for c in meta["columnas_numericas"]) + (
        meta["categorias_prioridad"][0],)


def aplicar(valores):
    for c, v in zip(meta["columnas_numericas"] + ["prioridad"], valores):
        st.session_state[c] = v


if "distancia_km" not in st.session_state:
    aplicar(valores_medios())


# ---------------------------------------------------------------- Dibujos (SVG)
def svg_escala(p):
    sx = lambda v: 10 + v * 380
    marca = (f'<circle cx="{sx(min(1, max(0, p))):.1f}" cy="29" r="8" fill="#1d4e89" stroke="#fff" stroke-width="2.5"/>'
             if p is not None else "")
    _, _, s = distribucion_dataset()
    ticks = "".join(
        f'<text x="{sx(t):.1f}" y="58" text-anchor="{"start" if t == 0 else "end" if t == 1 else "middle"}" '
        f'font-size="10" font-family="IBM Plex Mono, monospace" fill="#5b6475">{int(t * 100)}%</text>'
        for t in (0, .25, .5, .75, 1))
    return f"""<svg viewBox="0 0 400 64" width="100%" role="img" aria-label="Escala de probabilidad">
      <rect x="10" y="22" width="380" height="14" rx="7" fill="#e9edf3"/>
      <rect x="{sx(umbral - MARGEN):.1f}" y="22" width="{(2 * MARGEN) * 380:.1f}" height="14" fill="#fff4dc" stroke="#d48a0c"/>
      <rect x="{sx(s['pmin']):.1f}" y="40" width="{(s['pmax'] - s['pmin']) * 380:.1f}" height="3" rx="1.5" fill="#5b6475" opacity=".45"/>
      <line x1="{sx(umbral):.1f}" x2="{sx(umbral):.1f}" y1="16" y2="42" stroke="#1a1f2b" stroke-width="2"/>
      <text x="{sx(umbral):.1f}" y="11" text-anchor="middle" font-size="10" font-family="IBM Plex Mono, monospace" fill="#5b6475">umbral {pct(umbral)}</text>
      {ticks}{marca}</svg>"""


def svg_histograma(p_pedido):
    p, y, _ = distribucion_dataset()
    edges = np.arange(0.20, 0.775 + 1e-9, 0.025)
    idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    atr = np.bincount(idx[y == 1], minlength=len(edges) - 1)
    ati = np.bincount(idx[y == 0], minlength=len(edges) - 1)
    L, R, T, B = 50, 545, 14, 215
    hx = lambda v: L + (v - edges[0]) / (edges[-1] - edges[0]) * (R - L)
    ymax = int(np.ceil((atr + ati).max() / 25) * 25)
    hy = lambda c: B - c / ymax * (B - T)
    mono = 'font-size="10" font-family="IBM Plex Mono, monospace" fill="#5b6475"'
    s = [f'<rect x="{hx(umbral - MARGEN):.1f}" y="{T}" width="{hx(umbral + MARGEN) - hx(umbral - MARGEN):.1f}" height="{B - T}" fill="#fff4dc"/>']
    for c in range(0, ymax + 1, 25):
        s.append(f'<line x1="{L}" x2="{R}" y1="{hy(c):.1f}" y2="{hy(c):.1f}" stroke="#dde3ec"/>'
                 f'<text x="{L - 8}" y="{hy(c) + 4:.1f}" text-anchor="end" {mono}>{c}</text>')
    for i in range(len(edges) - 1):
        x, w = hx(edges[i]) + 1.5, hx(edges[i + 1]) - hx(edges[i]) - 3
        a, t = int(atr[i]), int(ati[i])
        if t:
            s.append(f'<rect x="{x:.1f}" y="{hy(t):.1f}" width="{w:.1f}" height="{B - hy(t):.1f}" fill="#278a5b" opacity=".85"/>')
        if a:
            s.append(f'<rect x="{x:.1f}" y="{hy(t + a):.1f}" width="{w:.1f}" height="{hy(t) - hy(t + a):.1f}" fill="#c8373c" opacity=".85"/>')
    s.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="#5b6475"/>')
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s.append(f'<text x="{hx(t):.1f}" y="{B + 16}" text-anchor="middle" {mono}>{int(round(t * 100))}%</text>')
    s.append(f'<text x="{(L + R) / 2}" y="{B + 32}" text-anchor="middle" font-size="10" fill="#5b6475">Probabilidad de atraso predicha</text>')
    s.append(f'<text x="12" y="{(T + B) / 2}" text-anchor="middle" font-size="10" fill="#5b6475" transform="rotate(-90 12 {(T + B) / 2})">Pedidos</text>')
    s.append(f'<line x1="{hx(umbral):.1f}" x2="{hx(umbral):.1f}" y1="{T}" y2="{B}" stroke="#1a1f2b" stroke-width="1.5" stroke-dasharray="4 3"/>')
    if p_pedido is not None:
        xm = hx(min(edges[-1], max(edges[0], p_pedido)))
        s.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{T - 4}" y2="{B}" stroke="#1d4e89" stroke-width="2.5"/>')
    return (f'<div class="chart"><svg viewBox="0 0 560 250" role="img" aria-label="Histograma de probabilidades predichas">'
            + "".join(s) + "</svg></div>")


# ---------------------------------------------------------------- Encabezado
st.markdown(
    """<div class="hero"><div><h1>LogistiX · Predicción de entregas atrasadas</h1>
    <p>Prototipo 2 · Pipeline scikit-learn + XGBoost calibrado, entrenado con el historial de 1.200 pedidos</p></div>
    <span class="chip">Sí / No / Riesgo moderado</span></div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Formulario | Resultado
col_form, col_res = st.columns([1, 1.1], gap="medium")

with col_form, st.container(border=True):
    st.subheader("Datos del pedido")
    valores = {}
    for col in meta["columnas_numericas"]:
        r = rangos[col]
        # Sin min/max en el widget: se permite salir del rango para poder avisarlo.
        valores[col] = st.number_input(ETIQUETAS.get(col, col), key=col, step=0.1, format="%.1f",
                                       help=f"Rango de entrenamiento: {num(r['min'])}–{num(r['max'])}")
        st.caption(f"rango entrenamiento {num(r['min'])}–{num(r['max'])}")
    if hasattr(st, "segmented_control"):
        valores["prioridad"] = st.segmented_control("Prioridad", meta["categorias_prioridad"], key="prioridad",
                                                    selection_mode="single") or meta["categorias_prioridad"][0]
    else:
        valores["prioridad"] = st.radio("Prioridad", meta["categorias_prioridad"], key="prioridad", horizontal=True)
    st.markdown('<span class="label">Ejemplos</span>', unsafe_allow_html=True)
    try:
        fila = st.container(horizontal=True)          # Streamlit >= 1.48: botones en una fila que se ajusta
    except TypeError:
        fila = st.container()
    with fila:
        for nombre, vals in EJEMPLOS.items():
            st.button(nombre, on_click=aplicar, args=(vals or valores_medios(),))

pedido = pd.DataFrame([valores], columns=meta["columnas_entrada"])
prob = float(modelo.predict_proba(pedido)[0][1])
fuera = [c for c in rangos if not rangos[c]["min"] <= valores[c] <= rangos[c]["max"]]

if abs(prob - umbral) < MARGEN:
    clase, titulo = "duda", "Riesgo moderado: el modelo no puede asegurarlo"
    texto = (f"La probabilidad está a menos de {num(MARGEN * 100)} puntos del umbral. En esta zona el modelo acierta "
             "poco más que el azar, así que no da un Sí/No firme.")
elif prob >= umbral:
    clase, titulo = "si", "Sí habrá entrega atrasada"
    texto = "Probabilidad sobre la zona de duda. Conviene revisar o priorizar este pedido."
else:
    clase, titulo = "no", "No habrá entrega atrasada"
    texto = "Probabilidad bajo la zona de duda. El modelo espera que llegue a tiempo."

with col_res, st.container(border=True):
    avisos = "".join(
        f'<div class="warn">{ETIQUETAS.get(c, c)} = {num(valores[c])} está fuera del rango de entrenamiento '
        f'({num(rangos[c]["min"])}–{num(rangos[c]["max"])}). La predicción puede ser poco confiable.</div>' for c in fuera)
    st.markdown(
        f"""<div class="verdict {clase}"><span class="label">Resultado</span><h3>{titulo}</h3></div>
        <div class="prob"><b>{pct(prob)}</b><span>probabilidad de atraso</span></div>
        {svg_escala(prob)}{avisos}<p class="note">{texto}</p>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Distribución del dataset
_, _, s = distribucion_dataset()
with st.container(border=True):
    st.subheader("Cómo se reparten las predicciones en el dataset")
    c1, c2 = st.columns([1.6, 1], gap="medium")
    c1.markdown(
        svg_histograma(prob) + """<div class="legend">
        <span><i style="background:#c8373c"></i>Se atrasaron</span>
        <span><i style="background:#278a5b"></i>Llegaron a tiempo</span>
        <span><i style="background:#fff4dc;border:1px solid #d48a0c"></i>Zona de riesgo moderado</span>
        <span><i style="background:#1d4e89"></i>Tu pedido</span></div>""",
        unsafe_allow_html=True,
    )
    n_txt = f"{s['n']:,}".replace(",", ".")   # 1.200 con separador de miles en español
    c2.markdown(
        f"""<dl class="facts">
        <div><dt>Rango de probabilidades predichas</dt><dd>{pct(s['pmin'], 0)} – {pct(s['pmax'], 0)}</dd></div>
        <div><dt>Pedidos en la zona de riesgo moderado ({pct(umbral - MARGEN)}–{pct(umbral + MARGEN)})</dt>
             <dd>{pct(s['zona'], 0)} <small>de {n_txt}</small></dd></div>
        <div><dt>Aciertos en respuestas firmes</dt><dd>{pct(s['firmes'])} <small>dataset completo · 64,2% en test</small></dd></div>
        </dl>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Limitaciones
m = meta["metricas_test"]
f1_txt = f"{m['f1']:.3f}".replace(".", ",")
with st.container(border=True):
    st.subheader("Limitaciones del modelo")
    st.markdown(
        f"""<p class="note" style="margin-top:0">El modelo ordena el riesgo mejor que el azar, pero se equivoca en muchos pedidos
        individuales. Úsalo para priorizar revisiones, no como decisión automática.</p>
        <div style="overflow-x:auto"><table class="metricas"><thead><tr><th>Métrica (conjunto de prueba, 240 pedidos)</th><th>Valor</th></tr></thead><tbody>
        <tr><td>ROC-AUC</td><td class="num">{num(round(m['roc_auc'], 3))} <span style="color:#5b6475">(IC 95%: {num(round(m['roc_auc_ic95'][0], 3))}–{num(round(m['roc_auc_ic95'][1], 3))})</span></td></tr>
        <tr><td>Accuracy</td><td class="num">{pct(m['accuracy'])}</td></tr>
        <tr><td>Precision (atraso)</td><td class="num">{pct(m['precision'])}</td></tr>
        <tr><td>Recall (atraso)</td><td class="num">{pct(m['recall'])}</td></tr>
        <tr><td>F1 (atraso)</td><td class="num">{f1_txt}</td></tr>
        </tbody></table></div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        "- **El límite está en los datos, no en el entrenamiento.** Una regresión logística llega al mismo ROC-AUC (≈0,65). "
        "Simplificar a 4 variables no costó precisión.\n"
        "- **`error_preparacion` no ayuda a predecir el atraso:** los pedidos con error se atrasan el 44,6% de las veces "
        "y los sin error el 48,0%.\n"
        "- **Sobre el Excel completo**, el modelo dice \"Sí\" en el 35% de los pedidos que no se atrasaron y \"No\" en el 40% de los que sí.\n"
        "- **Pedidos nuevos:** en el conjunto de prueba, las respuestas firmes aciertan el 64,2%. El 68,4% del dataset "
        "completo incluye pedidos que el modelo vio al entrenar."
    )

st.markdown(
    f"""<div class="pie">Umbral de decisión: {pct(umbral)} (umbral de Youden, no 50%) · Zona de riesgo moderado:
    {pct(umbral - MARGEN)}–{pct(umbral + MARGEN)} · Métricas en test: ROC-AUC {num(round(m['roc_auc'], 3))},
    accuracy {pct(m['accuracy'])}, F1 {f1_txt}.</div>""",
    unsafe_allow_html=True,
)
