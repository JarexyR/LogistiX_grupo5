"""LogistiX · Prototipo 2: predicción de entrega atrasada.

Respuesta Sí/No (umbral de Youden) + 4 niveles de riesgo que parten la zona de indecisión en el umbral.

Ejecutar: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent

st.set_page_config(page_title="LogistiX · Entregas atrasadas", page_icon="🚚", layout="wide")

# ---------------------------------------------------------------- Estilos
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
      :root {
        --ink: #1a1f2b; --muted: #5b6475; --line: #dde3ec; --track: #e9edf3; --primary: #1d4e89; --band: #0f2a44;
        --lv0: #278a5b; --lv0-soft: #e9f7ef; --lv0-ink: #13532f;
        --lv1: #c99a06; --lv1-soft: #fdf6dc; --lv1-ink: #5e4700;
        --lv2: #dd6b20; --lv2-soft: #fdeee2; --lv2-ink: #7a3410;
        --lv3: #c8373c; --lv3-soft: #fdecec; --lv3-ink: #8a1c1f;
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
      .note { font-size: .88rem; color: var(--muted); margin: .2rem 0 .6rem; max-width: 75ch; }
      .lv-0 { --c: var(--lv0); --c-soft: var(--lv0-soft); --c-ink: var(--lv0-ink); }
      .lv-1 { --c: var(--lv1); --c-soft: var(--lv1-soft); --c-ink: var(--lv1-ink); }
      .lv-2 { --c: var(--lv2); --c-soft: var(--lv2-soft); --c-ink: var(--lv2-ink); }
      .lv-3 { --c: var(--lv3); --c-soft: var(--lv3-soft); --c-ink: var(--lv3-ink); }
      .verdict { border-radius: 10px; padding: 1.05rem 1.2rem; border: 1px solid var(--c); background: var(--c-soft); color: var(--c-ink);
                 margin-bottom: .9rem; display: grid; gap: .35rem; justify-items: start; }
      .verdict h3 { font: 700 1.35rem/1.25 var(--f-sans); margin: 0; padding: 0; color: inherit; }
      .verdict .label { color: inherit; opacity: .8; }
      .nivel-chip { font: 600 .8rem var(--f-mono); letter-spacing: .04em; padding: 3px 10px; border-radius: 99px; border: 1px solid currentColor; }
      .prob { display: flex; align-items: baseline; gap: .6rem; flex-wrap: wrap; margin-bottom: .4rem; }
      .prob b { font: 600 3rem/1 var(--f-mono); color: var(--ink); }
      .prob span { color: var(--muted); }
      .warn { font-size: .9rem; border-left: 3px solid var(--lv1); background: var(--lv1-soft); color: var(--lv1-ink);
              padding: .5rem .75rem; border-radius: 0 6px 6px 0; margin: .5rem 0; }
      .niveles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: .4rem 0 .8rem; }
      @media (max-width: 820px) { .niveles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
      @media (max-width: 420px) { .niveles { grid-template-columns: minmax(0, 1fr); } }
      .nivel { border: 1px solid var(--line); border-top: 5px solid var(--c); border-radius: 10px; padding: 14px; display: grid; gap: 8px; align-content: start; background: #fff; }
      .nivel.activo { background: var(--c-soft); box-shadow: 0 0 0 2px var(--c); }
      .nivel .tit { font: 600 1rem/1.3 var(--f-sans); color: var(--ink); display: grid; gap: 6px; justify-items: start; }
      .nivel .resp { font: 600 .78rem var(--f-mono); color: var(--c-ink); background: var(--c-soft); border-radius: 99px; padding: 1px 8px; white-space: nowrap; }
      .nivel.activo .resp { background: #fff; }
      .nivel .rango { font: .8rem var(--f-mono); color: var(--muted); }
      .nivel .tasa { font: 600 1.7rem/1 var(--f-mono); color: var(--ink); }
      .nivel .tasa small { display: block; font: 400 .78rem var(--f-sans); color: var(--muted); margin-top: 4px; }
      .nivel .barra { height: 6px; background: var(--track); border-radius: 3px; overflow: hidden; }
      .nivel .barra i { display: block; height: 100%; background: var(--c); border-radius: 3px; }
      .nivel .pie { font-size: .8rem; color: var(--muted); }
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
      .pie-pagina { font-size: .82rem; color: var(--muted); border-top: 1px solid var(--line); padding-top: .9rem; margin-top: 1rem; }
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
# Ancho de cada nivel intermedio: el modelo es débil (AUC ~0.65) y cerca del umbral duda.
MARGEN = 0.075
CORTES = [umbral - MARGEN, umbral, umbral + MARGEN]

# Respuesta binaria por umbral + nivel de riesgo
NIVELES = [
    {"nombre": "Riesgo bajo", "corto": "Bajo", "respuesta": "No", "cautela": False},
    {"nombre": "Riesgo moderado", "corto": "Moderado", "respuesta": "No", "cautela": True},
    {"nombre": "Riesgo alto", "corto": "Alto", "respuesta": "Sí", "cautela": True},
    {"nombre": "Riesgo muy alto", "corto": "Muy alto", "respuesta": "Sí", "cautela": False},
]


def nivel_de(p):
    """0 = bajo, 1 = moderado, 2 = alto, 3 = muy alto (cada corte pertenece al nivel superior)."""
    return int(np.searchsorted(CORTES, p, side="right"))


@st.cache_data
def distribucion_dataset():
    """Probabilidades del Excel y estadísticas por nivel (tasa real de atraso en el conjunto de prueba)."""
    df = pd.read_excel(BASE / "LogistiX.xlsx")
    df["prioridad"] = df["prioridad"].astype(str).str.strip().str.capitalize()
    p = modelo.predict_proba(df[meta["columnas_entrada"]])[:, 1]
    y = df["entrega_atrasada"].to_numpy()
    # Misma partición que el notebook (test_size=0.2, random_state=42, estratificada)
    _, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    es_test = np.zeros(len(y), bool)
    es_test[idx_te] = True
    nivel = np.searchsorted(CORTES, p, side="right")
    niveles = [{"pct_pedidos": float((nivel == k).mean()),
                "tasa": float(y[nivel == k].mean()),
                "n_test": int(((nivel == k) & es_test).sum()),
                "tasa_test": float(y[(nivel == k) & es_test].mean())} for k in range(4)]
    pred = (p >= umbral).astype(int)
    return p, y, {"n": len(p), "pmin": float(p.min()), "pmax": float(p.max()),
                  "acc_test": float((pred[es_test] == y[es_test]).mean()), "niveles": niveles}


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
    if d == 0:   # enteros: redondeo hacia arriba en el empate (62,5% -> 63%), igual que la página web
        return f"{int(np.floor(v * 100 + 0.5))}%"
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

MONO = 'font-size="10" font-family="IBM Plex Mono, monospace" fill="#5b6475"'
SOFT = ["#e9f7ef", "#fdf6dc", "#fdeee2", "#fdecec"]
FUERTE = ["#278a5b", "#c99a06", "#dd6b20", "#c8373c"]
TINTA = ["#13532f", "#5e4700", "#7a3410", "#8a1c1f"]


# ---------------------------------------------------------------- Dibujos (SVG)
def svg_escala(p, k):
    sx = lambda v: 10 + v * 380
    _, _, s = distribucion_dataset()
    bordes = [0.0] + CORTES + [1.0]
    partes = []
    for i in range(4):
        x0, w = sx(bordes[i]), sx(bordes[i + 1]) - sx(bordes[i])
        partes.append(f'<rect x="{x0:.1f}" y="24" width="{w:.1f}" height="14" fill="{SOFT[i]}"/>'
                      f'<rect x="{x0:.1f}" y="38" width="{w:.1f}" height="4" fill="{FUERTE[i]}"/>')
    ticks = "".join(f'<text x="{sx(v):.1f}" y="66" text-anchor="{a}" {MONO}>{t}</text>' for v, t, a in
                    [(0, "0%", "start"), (CORTES[0], pct(CORTES[0], 0), "end"), (CORTES[2], pct(CORTES[2], 0), "start"), (1, "100%", "end")])
    return f"""<svg viewBox="0 0 400 74" width="100%" role="img" aria-label="Escala de probabilidad con 4 niveles de riesgo">
      {''.join(partes)}
      <rect x="{sx(s['pmin']):.1f}" y="47" width="{(s['pmax'] - s['pmin']) * 380:.1f}" height="3" rx="1.5" fill="#5b6475" opacity=".4"/>
      <line x1="{sx(umbral):.1f}" x2="{sx(umbral):.1f}" y1="17" y2="44" stroke="#1a1f2b" stroke-width="2"/>
      <text x="{sx(umbral):.1f}" y="12" text-anchor="middle" {MONO}>umbral {pct(umbral)} · No | Sí</text>
      {ticks}
      <circle cx="{sx(min(1, max(0, p))):.1f}" cy="31" r="8" fill="{FUERTE[k]}" stroke="#fff" stroke-width="2.5"/></svg>"""


def svg_histograma(p_pedido):
    p, y, _ = distribucion_dataset()
    edges = np.arange(0.20, 0.775 + 1e-9, 0.025)
    idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    atr = np.bincount(idx[y == 1], minlength=len(edges) - 1)
    ati = np.bincount(idx[y == 0], minlength=len(edges) - 1)
    L, R, T, B = 50, 545, 26, 225
    hx = lambda v: L + (min(edges[-1], max(edges[0], v)) - edges[0]) / (edges[-1] - edges[0]) * (R - L)
    ymax = int(np.ceil((atr + ati).max() / 25) * 25)
    hy = lambda c: B - c / ymax * (B - T)
    s = []
    bordes = [edges[0]] + CORTES + [edges[-1]]
    for i in range(4):
        x0, x1 = hx(bordes[i]), hx(bordes[i + 1])
        s.append(f'<rect x="{x0:.1f}" y="{T}" width="{x1 - x0:.1f}" height="{B - T}" fill="{SOFT[i]}"/>'
                 f'<rect x="{x0:.1f}" y="{T - 6}" width="{x1 - x0:.1f}" height="4" fill="{FUERTE[i]}"/>'
                 f'<text x="{(x0 + x1) / 2:.1f}" y="{T - 11}" text-anchor="middle" font-size="10" '
                 f'font-family="IBM Plex Mono, monospace" fill="{TINTA[i]}">{NIVELES[i]["corto"]}</text>')
    for c in range(0, ymax + 1, 25):
        s.append(f'<line x1="{L}" x2="{R}" y1="{hy(c):.1f}" y2="{hy(c):.1f}" stroke="#dde3ec"/>'
                 f'<text x="{L - 8}" y="{hy(c) + 4:.1f}" text-anchor="end" {MONO}>{c}</text>')
    for i in range(len(edges) - 1):
        x, w = hx(edges[i]) + 1.5, hx(edges[i + 1]) - hx(edges[i]) - 3
        a, t = int(atr[i]), int(ati[i])
        if t:
            s.append(f'<rect x="{x:.1f}" y="{hy(t):.1f}" width="{w:.1f}" height="{B - hy(t):.1f}" fill="#b9c5d6"/>')
        if a:
            s.append(f'<rect x="{x:.1f}" y="{hy(t + a):.1f}" width="{w:.1f}" height="{hy(t) - hy(t + a):.1f}" fill="#1d4e89"/>')
    s.append(f'<line x1="{L}" x2="{R}" y1="{B}" y2="{B}" stroke="#5b6475"/>')
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s.append(f'<text x="{hx(t):.1f}" y="{B + 16}" text-anchor="middle" {MONO}>{int(round(t * 100))}%</text>')
    s.append(f'<text x="{(L + R) / 2}" y="{B + 32}" text-anchor="middle" font-size="10" fill="#5b6475">Probabilidad de atraso predicha</text>')
    s.append(f'<text x="12" y="{(T + B) / 2}" text-anchor="middle" font-size="10" fill="#5b6475" transform="rotate(-90 12 {(T + B) / 2})">Pedidos</text>')
    s.append(f'<line x1="{hx(umbral):.1f}" x2="{hx(umbral):.1f}" y1="{T}" y2="{B}" stroke="#1a1f2b" stroke-width="1.5" stroke-dasharray="4 3"/>')
    s.append(f'<line x1="{hx(p_pedido):.1f}" x2="{hx(p_pedido):.1f}" y1="{T}" y2="{B}" stroke="#1a1f2b" stroke-width="3"/>')
    return (f'<div class="chart"><svg viewBox="0 0 560 262" role="img" aria-label="Histograma de probabilidades predichas con los 4 niveles de riesgo">'
            + "".join(s) + "</svg></div>")


# ---------------------------------------------------------------- Encabezado
st.markdown(
    """<div class="hero"><div><h1>LogistiX · Predicción de entregas atrasadas</h1>
    <p>Prototipo 2 · Pipeline scikit-learn + XGBoost calibrado, entrenado con el historial de 1.200 pedidos</p></div>
    <span class="chip">Sí / No · 4 niveles de riesgo</span></div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Formulario | Respuesta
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
k = nivel_de(prob)
nv = NIVELES[k]
_, _, s = distribucion_dataset()
tasa_k = pct(s["niveles"][k]["tasa_test"], 0)
fuera = [c for c in rangos if not rangos[c]["min"] <= valores[c] <= rangos[c]["max"]]

titulo = "Sí, habrá entrega atrasada" if nv["respuesta"] == "Sí" else "No habrá entrega atrasada"
chip = nv["nombre"] + (" · con cautela" if nv["cautela"] else "")
EXPLICA = [
    f"La probabilidad está bajo {pct(CORTES[0], 0)}. En el conjunto de prueba, el {tasa_k} de los pedidos de este nivel se atrasó.",
    f"Está bajo el umbral, pero a menos de {num(MARGEN * 100)} puntos. El {tasa_k} de los pedidos parecidos se atrasó: tómalo como un No con cautela.",
    f"Supera el umbral por menos de {num(MARGEN * 100)} puntos. El {tasa_k} de los pedidos parecidos se atrasó: tómalo como un Sí con cautela.",
    f"Probabilidad de {pct(CORTES[2], 0)} o más. El {tasa_k} de los pedidos de este nivel se atrasó: conviene priorizarlo.",
]

with col_res, st.container(border=True):
    avisos = "".join(
        f'<div class="warn">{ETIQUETAS.get(c, c)} = {num(valores[c])} está fuera del rango de entrenamiento '
        f'({num(rangos[c]["min"])}–{num(rangos[c]["max"])}). La predicción puede ser poco confiable.</div>' for c in fuera)
    st.markdown(
        f"""<div class="verdict lv-{k}"><span class="label">Respuesta</span><h3>{titulo}</h3>
        <span class="nivel-chip">{chip}</span></div>
        <div class="prob"><b>{pct(prob)}</b><span>probabilidad de atraso</span></div>
        {svg_escala(prob, k)}{avisos}<p class="note">{EXPLICA[k]}</p>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Gradiente de riesgo
def rango_texto(i):
    if i == 0:
        return f"&lt; {pct(CORTES[0])}"
    if i == 3:
        return f"≥ {pct(CORTES[2])}"
    return f"{pct(CORTES[i - 1])}–{pct(CORTES[i])}"


tarjetas = "".join(
    f"""<div class="nivel lv-{i}{' activo' if i == k else ''}">
      <div class="tit"><span>{n['nombre']}</span><span class="resp">{n['respuesta']}{' · con cautela' if n['cautela'] else ''}</span></div>
      <span class="rango">{rango_texto(i)}</span>
      <span class="tasa">{pct(d['tasa_test'], 0)}<small>se atrasó en test ({d['n_test']} pedidos)</small></span>
      <span class="barra"><i style="width:{d['tasa_test'] * 100:.1f}%"></i></span>
      <span class="pie">{pct(d['pct_pedidos'], 0)} de los pedidos del dataset</span></div>"""
    for i, (n, d) in enumerate(zip(NIVELES, s["niveles"])))

with st.container(border=True):
    st.subheader("Gradiente de riesgo")
    st.markdown(
        f"""<p class="note">La respuesta Sí/No se decide con el umbral. Los niveles muestran qué tan lejos está el pedido
        de ese umbral y cuántos pedidos parecidos se atrasaron de verdad.</p>
        <div class="niveles">{tarjetas}</div>
        <p class="note">Porcentaje de atrasos reales medido con los 240 pedidos de prueba, que el modelo no vio al entrenar.
        En el dataset completo: {' · '.join(pct(d['tasa'], 0) for d in s['niveles'])}.</p>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Distribución del dataset
with st.container(border=True):
    st.subheader("Cómo se reparten las predicciones en el dataset")
    c1, c2 = st.columns([1.6, 1], gap="medium")
    c1.markdown(
        svg_histograma(prob) + """<div class="legend">
        <span><i style="background:#1d4e89"></i>Se atrasaron</span>
        <span><i style="background:#b9c5d6"></i>Llegaron a tiempo</span>
        <span><i style="background:#1a1f2b;width:3px"></i>Tu pedido</span></div>""",
        unsafe_allow_html=True,
    )
    intermedios = s["niveles"][1]["pct_pedidos"] + s["niveles"][2]["pct_pedidos"]
    n_txt = f"{s['n']:,}".replace(",", ".")   # 1.200 con separador de miles en español
    c2.markdown(
        f"""<dl class="facts">
        <div><dt>Rango de probabilidades predichas</dt><dd>{pct(s['pmin'], 0)} – {pct(s['pmax'], 0)}</dd></div>
        <div><dt>Pedidos en los niveles intermedios (moderado y alto)</dt><dd>{pct(intermedios, 0)} <small>de {n_txt}</small></dd></div>
        <div><dt>Aciertos de la respuesta Sí/No</dt><dd>{pct(s['acc_test'])} <small>en test</small></dd></div>
        </dl>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- Limitaciones
m = meta["metricas_test"]
f3 = lambda v: f"{v:.3f}".replace(".", ",")
with st.container(border=True):
    st.subheader("Limitaciones del modelo")
    st.markdown(
        f"""<p class="note">El modelo ordena el riesgo mejor que el azar, pero se equivoca en muchos pedidos
        individuales. Úsalo para priorizar revisiones, no como decisión automática.</p>
        <div style="overflow-x:auto"><table class="metricas"><thead><tr><th>Métrica de la respuesta Sí/No (conjunto de prueba, 240 pedidos)</th><th>Valor</th></tr></thead><tbody>
        <tr><td>ROC-AUC</td><td class="num">{f3(m['roc_auc'])} <span style="color:#5b6475">(IC 95%: {f3(m['roc_auc_ic95'][0])}–{f3(m['roc_auc_ic95'][1])})</span></td></tr>
        <tr><td>Accuracy</td><td class="num">{pct(m['accuracy'])}</td></tr>
        <tr><td>Precision (atraso)</td><td class="num">{pct(m['precision'])}</td></tr>
        <tr><td>Recall (atraso)</td><td class="num">{pct(m['recall'])}</td></tr>
        <tr><td>F1 (atraso)</td><td class="num">{f3(m['f1'])}</td></tr>
        </tbody></table></div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        "- **El límite está en los datos, no en el entrenamiento.** Una regresión logística llega al mismo ROC-AUC (≈0,65). "
        "Simplificar a 4 variables no costó precisión.\n"
        "- **Los niveles intermedios son casi una moneda al aire.** En \"moderado\" y \"alto\" se atrasa cerca de la mitad "
        "de los pedidos; por eso la respuesta va \"con cautela\".\n"
        "- **`error_preparacion` no ayuda a predecir el atraso:** los pedidos con error se atrasan el 44,6% de las veces "
        "y los sin error el 48,0%.\n"
        "- **Las cifras por nivel se miden en el conjunto de prueba**, con pedidos que el modelo no vio al entrenar. "
        "Con más datos, estos porcentajes serían más estables."
    )

st.markdown(
    f"""<div class="pie-pagina">Umbral de decisión: {pct(umbral)} (umbral de Youden, no 50%) · Niveles: bajo &lt; {pct(CORTES[0])}
    ≤ moderado &lt; {pct(CORTES[1])} ≤ alto &lt; {pct(CORTES[2])} ≤ muy alto · Métricas en test: ROC-AUC {f3(m['roc_auc'])},
    accuracy {pct(m['accuracy'])}, F1 {f3(m['f1'])}.</div>""",
    unsafe_allow_html=True,
)
