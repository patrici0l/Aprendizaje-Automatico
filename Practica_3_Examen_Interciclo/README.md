# Práctica 3 (Examen Interciclo): Machine Learning (RNN, SVM) aplicado en Retail

**Carrera:** Computación — Universidad Politécnica Salesiana (UPS Ecuador)  
**Asignatura:** Aprendizaje Automático | **Docente:** Ing. Remigio Hurtado, PhD.  
**Objetivo:** Comprender y aplicar Machine Learning para problemas reales en la industria de retail.

---

## Entregables Generados en Esta Carpeta

### 1. Plantilla de Feedback para Empresas (Actividad 3.6 — 10 pts)
- `feedback_empresas/Plantilla_Feedback_Empresas.pdf` (1 página A4 lista para imprimir/llenar en entrevistas)
- `feedback_empresas/Plantilla_Feedback_Empresas.md` (copia editable por empresa: `EMP-01_...md`, `EMP-02_...md`)
- `feedback_empresas/Plantilla_Feedback_Empresas.html`
- `feedback_empresas/GUIA_USO_FEEDBACK.md`

### 2. Dataset Ajustado y Scripts (Actividad 3.1 y 3.5)
- `scripts/generar_dataset_ajustado.py`: amplía el histórico a **120 días continuos** (`2024-03-01` a `2024-06-28`, **1,200 registros** = 10 productos × 120 días) manteniendo las escalas reales de *FreshRetailNet-50K* con quincenas, feriados, promociones e inercia temporal.
- `data/inventory.csv`: catálogo de 10 productos (6 categorías) enriquecido con `precio_unitario_usd` y `punto_reorden`.
- `data/sales_history.csv`: 1,200 registros diarios sin nulos ni duplicados.
- `data/sales_features_p3.csv`: dataset con rezagos causales (`lag_1`, `lag_7`, medias móviles 7d/14d) y variables cíclicas.
- `scripts/generar_reporte_ejecutivo_p3.py`: genera las figuras ejecutivas y el PDF del pitch consumiendo el modelo registrado en MLflow.

### 3. Cuadernos Jupyter Ejecutados (`.ipynb` y `.html`) (Actividades 3.1 – 3.4 y 3.7)
1. **`notebooks/01_EDA_Optimizacion_MLflow.ipynb`** / **`.html`**:
   - EDA temporal (120 días, estacionalidad semanal, quincenas, feriados, Pareto 80/20).
   - Partición estrictamente cronológica (**760** filas entrenamiento / **300** filas test futuro de 30 días, sin *data leakage*) + `TimeSeriesSplit(5)`.
   - 24 experimentos en MLflow comparando Baseline sin rezagos vs. *Fine Tuning* SVR (4 kernels × 5 `C`) vs. Ridge Interpretable vs. MLP Red Neuronal vs. Random Forest.
2. **`notebooks/02_Prediccion_MLflow_Analisis_Productos.ipynb`** / **`.html`**:
   - Función `predecir_demanda_mlflow(..., modelo_mlflow=...)` y `predecir_batch_mlflow(...)` conectadas directamente al **MLflow Model Registry** (parámetro `modelo_mlflow`).
   - Análisis detallado de 2 productos de categorías distintas (`ID 4 Cable HDMI 4K` en *Accesorios* e `ID 70 Monitor LG 24"` en *Computación*), elasticidad al descuento y explicabilidad orientada a negocio.
   - Conclusiones y 7 referencias en formato **APA 7.ª edición**.

### 4. Resultados Registrados en MLflow Model Registry (`mlflow.db`)
| Modelo Registrado (URI) | Familia | `RMSE_Test` | `MAE_Test` | `MAPE_Test` | `R2_Test` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`models:/Retail_SVR_Optimizado/1`** | SVR Temporal (`linear, C=5.0`) | **259.69 u** | **112.58 u** | **8.09 %** | **0.9849** |
| `models:/Retail_MLP_Temporal/1` | Red Neuronal MLP (`lbfgs`) | 277.95 u | 122.01 u | 8.37 % | 0.9827 |
| `models:/Retail_Ridge_Interpretable/1` | Lineal Interpretable (`Ridge`) | 328.55 u | 132.38 u | **7.96 %** | 0.9759 |
| `models:/Retail_SVR_Baseline/1` | Baseline P2 sin rezagos | 372.76 u | 157.85 u | 10.16 % | 0.9689 |

### 5. Reporte Ejecutivo en PDF para el Pitch (Actividad 3.5 — 5 pts)
- `reportes/Reporte_Ejecutivo_Retail_Pitch.pdf` (2 páginas A4 listas para presentar a empresas) y `reportes/Reporte_Ejecutivo_Retail_Pitch.html`.

---

## Cómo Abrir MLflow UI de Práctica 3

Desde `Practica_3_Examen_Interciclo/`:
```powershell
cd Practica_3_Examen_Interciclo
..\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```
Abrir `http://127.0.0.1:5000` para revisar el experimento **`Practica3_Retail_Optimizacion_Temporal`** y la pestaña **`Models`** con los 4 modelos registrados.

---

## Siguiente Paso Pendiente (Actividad 3.6 — 10 pts)
1. Llevar `reportes/Reporte_Ejecutivo_Retail_Pitch.pdf` y `feedback_empresas/Plantilla_Feedback_Empresas.pdf` (o `.md`) a *N* empresas de retail.
2. Guardar las fichas llenas como `feedback_empresas/EMP-01_<Empresa>.md`, `EMP-02_<Empresa>.md`, etc.
3. Consolidar el **Informe Final de Feedback de Empresas** (con todas las fichas como anexos) y actualizar las conclusiones finales antes de subir al AVAC.
