# LogistiX · Prototipo 2: predicción de entregas atrasadas

Aplicación web (Streamlit) que predice si un pedido **tendrá entrega atrasada (Sí/No)** y su **probabilidad**, usando el pipeline (scikit-learn + XGBoost calibrado) entrenado en Google Colab.

## Ejecutar localmente

Requiere Python 3.10–3.14.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501

## Archivos

| Archivo | Descripción |
|---|---|
| `app.py` | Interfaz web: formulario, validación de rangos y resultado |
| `IA_LOGISTIX_simplificado.ipynb` | Notebook de Colab: limpieza, entrenamiento, calibración, umbral y exportación |
| `modelo_atraso_logistix.joblib` | Pipeline completo (OneHotEncoder + XGBoost + calibración sigmoid). No requiere preprocesar a mano |
| `metadata_modelo.json` | Columnas de entrada (en orden), categorías de prioridad, rangos de entrenamiento, umbral de decisión y métricas de test |
| `LogistiX.xlsx` | Dataset (1200 pedidos) |

## Variables

- **Objetivo:** `entrega_atrasada` (0/1)
- **Entradas (en este orden):** `distancia_km`, `carga_bodega_pct`, `tiempo_picking_min`, `prioridad` (Alta / Normal / Urgente)
- **Descartadas:** `pedido_id`, `error_preparacion` (objetivo del Prototipo 1), `unidades`, `stock_disponible`

La app decide Sí/No comparando la probabilidad con `umbral_decision` del JSON (umbral de Youden, no 0,5) y avisa si un valor queda fuera del rango visto en entrenamiento.

## Al reentrenar en Colab

El notebook reescribe `requirements.txt` con las versiones de Colab. Antes de usarlo:

- Cambiar `xgboost` a una versión **distinta** de la de Colab: con la misma versión, el `.joblib` falla en Windows con `input stream corrupted`.
- Cambiar `pandas==X` por `pandas>=X` si la versión fijada no tiene instalador para tu Python.
