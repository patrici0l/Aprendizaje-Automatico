# Práctica 3 (Examen Interciclo): Machine Learning (RNN, SVM) aplicado en Retail

**Carrera:** Computación — Universidad Politécnica Salesiana (UPS Ecuador)  
**Asignatura:** Aprendizaje Automático | **Docente:** Ing. Remigio Hurtado, PhD.  
**Estudiantes:** PM Angel Patricio Lucero Loja, Joel Fernando Mejia Quizhpi, Elian David Villa Hernandez, Erick Andres Salinas Otavalo  
**Objetivo:** Comprender y aplicar Machine Learning para problemas reales en la industria de retail.

---

## Editar los documentos y publicar los PDF

Los originales editables están en Word. Los dos informes están en `reportes/`, la ficha en blanco en `feedback_empresas/plantilla/` y cada ficha completada junto a los datos del local. Los anexos del informe son copias editables de las fichas. Si se corrige una entrevista, actualizar también su anexo.

Después de guardar los cambios en Word, usar **Archivo → Exportar → Crear PDF** o ejecutar `.\scripts\exportar_pdf_desde_word.ps1` en Windows con Word instalado para publicar todos los PDF. Los cuadernos de Jupyter siguen siendo los originales del análisis.

## Entregables para el AVAC

1. **Cuadernos de Jupyter (`.ipynb` y `.html`) — Actividades 3.1, 3.2, 3.3 y 3.4 (3 pts):**
   - `notebooks/01_EDA_Optimizacion_MLflow.ipynb` y `.html`
   - `notebooks/02_Prediccion_MLflow_Analisis_Productos.ipynb` y `.html`
2. **Reporte Ejecutivo en PDF — Actividad 3.5 (5 pts):**
   - `reportes/Reporte_Ejecutivo_Retail_Pitch.pdf` (2 páginas A4 para el pitch ante empresas)
3. **Informe Consolidado de Feedback de Empresas (con 4 Anexos) — Actividad 3.6 (10 pts) y 3.7 (2 pts):**
   - `reportes/Informe_Consolidado_Feedback_Empresas.pdf` (7 páginas A4: 3 páginas consolidadas + 4 fichas individuales `EMP-01` a `EMP-04` como anexos; incluye constancia explícita de que **JCEV CORP** no respondió ni recibió al equipo y no se obtuvo información)

---

## Organización de `feedback_empresas/`

- `feedback_empresas/consolidado_feedback.json` y `consolidado_feedback.csv` — Tabla consolidada de las 4 entrevistas completadas y registro de la visita no concretada (`JCEV CORP`).
- `feedback_empresas/plantilla/` — Plantilla en blanco (`Plantilla_Feedback_Empresas.md/.html/.pdf` y guía de uso).
- `feedback_empresas/empresas/` — Carpeta independiente por cada empresa entrevistada (con ficha en `.json`, `.md`, `.html`, `.pdf`, `README.md` y subcarpeta `datos_muestra/` lista para almacenar su exportación CSV/Excel):
  - `EMP-01_Comercial_Elian_David/` (*Papelería*, Chordeleg — Prom. `4.60/5`, Sí comparte muestra 12 meses)
  - `EMP-02_CopyPapel/` (*Papelería, copias e impresión*, Chordeleg — Prom. `4.80/5`, Sí comparte muestra 3 meses)
  - `EMP-03_Bizancio_Sucursal_Ricaurte/` (*Mueblería y tecnología*, Cuenca — Prom. `4.60/5`, Tel: `0989347144`)
  - `EMP-04_Bizancio_Sucursal_San_Blas/` (*Mueblería*, Cuenca — Prom. `4.60/5`)

> **Nota sobre JCEV CORP:** Nunca dio respuesta para coordinar la visita, no se encontraba nadie disponible al acudir y no recibieron al equipo; no se obtuvo ningún dato ni feedback de esa empresa.

---

## Resultados Clave del Proyecto

### Modelo Registrado en MLflow (`mlflow.db`)
| Modelo Registrado (URI) | Familia | `RMSE_Test` | `MAE_Test` | `MAPE_Test` | `R2_Test` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`models:/Retail_SVR_Optimizado/1`** | SVR Temporal (`linear, C=5.0`) | **259.69 u** | **112.58 u** | **8.09 %** | **0.9849** |
| `models:/Retail_MLP_Temporal/1` | Red Neuronal MLP (`lbfgs`) | 277.95 u | 122.01 u | 8.37 % | 0.9827 |
| `models:/Retail_Ridge_Interpretable/1` | Lineal Interpretable (`Ridge`) | 328.55 u | 132.38 u | **7.96 %** | 0.9759 |
| `models:/Retail_SVR_Baseline/1` | Baseline P2 sin rezagos | 372.76 u | 157.85 u | 10.16 % | 0.9689 |

### Validación con Empresas (`N = 4` entrevistas, ~4,450 SKUs acumulados)
- **Evaluación global:** **`4.65 / 5.00`** (`Relevancia: 5.00`, `Interés en piloto: 5.00`, `Claridad visual: 4.75`, `Utilidad: 4.50`, `Confianza: 4.00`).
- **Disponibilidad de datos:** **100 %** (4/4) usa sistemas **ERP/POS** con exportación **CSV/Excel**; **2** empresas listas para enviar muestra directa y **2** en autorización gerencial.

---

## Cómo Abrir MLflow UI de Práctica 3

```powershell
cd Practica_3_Examen_Interciclo
..\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```
Abrir `http://127.0.0.1:5000` para inspeccionar el experimento **`Practica3_Retail_Optimizacion_Temporal`** y la pestaña **`Models`**.
