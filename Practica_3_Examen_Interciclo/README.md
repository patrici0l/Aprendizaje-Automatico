# Práctica 3 (Examen Interciclo): Machine Learning (RNN, SVM) aplicado en Retail

**Carrera:** Computación — Universidad Politécnica Salesiana (UPS Ecuador)  
**Asignatura:** Aprendizaje Automático | **Docente:** Ing. Remigio Hurtado, PhD.  
**Estudiantes:** PM Angel Patricio Lucero Loja, Joel Fernando Mejia Quizhpi, Elian David Villa Hernandez, Erick Andres Salinas Otavalo  
**Objetivo:** Comprender y aplicar Machine Learning para problemas reales en la industria de retail.

---

## Carpetas de trabajo

El análisis comienza en los [cuadernos](notebooks/). Los [reportes](reportes/) reúnen los entregables y las [fichas llenadas a mano](feedback_empresas/informe_empresas.pdf) permiten consultar la evidencia de cada local.

## Editar los documentos y publicar los PDF

Los originales editables están en Word. Los dos informes están en `reportes/` y la ficha en blanco está en `feedback_empresas/plantilla/`. El consolidado actualizado reproduce los escaneos originales como anexos.

Después de guardar los cambios en Word, usar **Archivo → Exportar → Crear PDF** o ejecutar `.\scripts\exportar_pdf_desde_word.ps1` en Windows con Word instalado para publicar todos los PDF. Los cuadernos de Jupyter siguen siendo los originales del análisis.

## Entregables para el AVAC

1. **Cuadernos de Jupyter (`.ipynb` y `.html`) — Actividades 3.1, 3.2, 3.3 y 3.4 (3 pts):**
   - `notebooks/01_EDA_Optimizacion_MLflow.ipynb` y `.html`
   - `notebooks/02_Prediccion_MLflow_Analisis_Productos.ipynb` y `.html`
2. **Reporte Ejecutivo en PDF — Actividad 3.5 (5 pts):**
   - `reportes/Reporte_Ejecutivo_Retail_Pitch.pdf` (2 páginas A4 para el pitch ante empresas)
3. **Informe Consolidado de Feedback de Empresas (con 5 anexos) — Actividad 3.6 (10 pts) y 3.7 (2 pts):**
   - `reportes/Informe_Consolidado_Feedback_Empresas.pdf` (resumen de resultados, registro desagregado de once locales, cinco fichas escaneadas y referencias).

---

## Organización de `feedback_empresas/`

- `registro_empresas.csv` recoge los once contactos.
- `consolidado_feedback.csv` contiene las evaluaciones verificadas.
- `informe_empresas.pdf` contiene las cinco fichas originales. Para la entrega se utiliza el consolidado Word o PDF de `reportes/`.

---

## Resultados Clave del Proyecto

### Modelo Registrado en MLflow (`mlflow.db`)
| Modelo Registrado (URI) | Familia | `RMSE_Test` | `MAE_Test` | `MAPE_Test` | `R2_Test` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`models:/Retail_SVR_Optimizado/1`** | SVR Temporal (`linear, C=5.0`) | **259.69 u** | **112.58 u** | **8.09 %** | **0.9849** |
| `models:/Retail_MLP_Temporal/1` | Red Neuronal MLP (`lbfgs`) | 277.95 u | 122.01 u | 8.37 % | 0.9827 |
| `models:/Retail_Ridge_Interpretable/1` | Lineal Interpretable (`Ridge`) | 328.55 u | 132.38 u | **7.96 %** | 0.9759 |
| `models:/Retail_SVR_Baseline/1` | Baseline P2 sin rezagos | 372.76 u | 157.85 u | 10.16 % | 0.9689 |

### Validación con empresas

Once locales contactados, cinco entrevistas y seis contactos sin respuesta. Media de las cinco fichas: 3,64/5. Tres locales aceptaron compartir una muestra y dos declinaron.

---

## Cómo Abrir MLflow UI de Práctica 3

```powershell
cd Practica_3_Examen_Interciclo
..\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```
Abrir `http://127.0.0.1:5000` para inspeccionar el experimento **`Practica3_Retail_Optimizacion_Temporal`** y la pestaña **`Models`**.
