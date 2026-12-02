# LogistiX · Prototipo 2: predicción de entregas atrasadas

Aplicación web (Streamlit) que predice si un pedido **tendrá entrega atrasada (Sí/No)** y su **probabilidad**, usando el pipeline (scikit-learn + XGBoost calibrado) entrenado en Google Colab.

https://logistixgrupo5-sf9fywkze4h4t72c3ja2im.streamlit.app/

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
| `IA_LOGISTIX_JIMENESROJASPERALTA.ipynb` | Versión corregida y comentada del notebook: selección de variables solo con train, filas de control en la comparación, comparación justa con la regresión logística, validación de entradas que bloquea datos inválidos, importancia por permutación y conclusiones. Mismo modelo y mismos resultados |
| `modelo_atraso_logistix.joblib` | Pipeline completo (OneHotEncoder + XGBoost + calibración sigmoid). No requiere preprocesar a mano |
| `metadata_modelo.json` | Columnas de entrada (en orden), categorías de prioridad, rangos de entrenamiento, umbral de decisión y métricas de test |
| `LogistiX.xlsx` | Dataset (1200 pedidos) |

## Variables

- **Objetivo:** `entrega_atrasada` (0/1)
- **Entradas (en este orden):** `distancia_km`, `carga_bodega_pct`, `tiempo_picking_min`, `prioridad` (Alta / Normal / Urgente)
- **Descartadas:** `pedido_id`, `error_preparacion` (objetivo del Prototipo 1), `unidades`, `stock_disponible`

La app decide Sí/No comparando la probabilidad con `umbral_decision` del JSON (umbral de Youden, no 0,5) y avisa si un valor queda fuera del rango visto en entrenamiento.

## Limitaciones del modelo

El modelo ordena el riesgo mejor que el azar, pero se equivoca en muchos pedidos individuales:

| Métrica | Valor |
|---|---|
| ROC-AUC en test | 0,645 (IC 95 %: 0,577–0,713) |
| Accuracy en test | 59,2 % |
| Rango de probabilidades predichas (dataset completo) | 24 %–73 % |

- **El límite está en los datos, no en el entrenamiento.** Una regresión logística con *todas* las columnas del Excel (incluidas `unidades`, `stock_disponible` y `error_preparacion`) llega al mismo ROC-AUC (≈0,65, validación cruzada). Simplificar a 4 variables no costó precisión.
- **`error_preparacion` no ayuda a predecir el atraso:** los pedidos con error se atrasan el 44,6 % de las veces y los sin error el 48,0 %.
- **Sobre el Excel completo**, la app dice "Sí" en el 35 % de los pedidos que no se atrasaron y "No" en el 40 % de los que sí.

### Zona de riesgo moderado

Como la mayoría de las probabilidades queda cerca del umbral (49,5 %), la app no da un Sí/No firme cuando la probabilidad está a menos de 7,5 puntos del umbral (42,0 %–57,0 %). En ese caso muestra **"Riesgo moderado: el modelo no puede asegurarlo"**.

- El 45 % de los pedidos del Excel cae en esa zona.
- En el resto, las respuestas firmes aciertan el 68,4 % (sobre el dataset completo, que incluye los datos de entrenamiento; en pedidos nuevos se espera algo menos).

El margen está en `MARGEN` dentro de `app.py` y se mueve con `umbral_decision` si se reentrena.

## Al reentrenar en Colab

El notebook reescribe `requirements.txt` con las versiones de Colab. Antes de usarlo:

- Cambiar `xgboost` a una versión **distinta** de la de Colab: con la misma versión, el `.joblib` falla en Windows con `input stream corrupted`.
- Cambiar `pandas==X` por `pandas>=X` si la versión fijada no tiene instalador para tu Python.
