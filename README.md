# Aprendizaje Automático — Prácticas y Examen Interciclo

**Carrera:** Computación — Universidad Politécnica Salesiana (UPS Ecuador)  
**Docente:** Ing. Remigio Hurtado, PhD.

Este repositorio organiza de forma separada las prácticas de la asignatura y el proyecto de Examen Interciclo, compartiendo el entorno virtual raíz (`.venv/`) y `requirements.txt`.

---

## Estructura del Workspace

1. **[`Practica_1_RNN_Series_Temporales/`](Practica_1_RNN_Series_Temporales/README.md)**
   - **Tema:** Aprendizaje Profundo y Series Temporales (RNN / LSTM) sobre `FreshRetailNet-50K`.
   - **Contenido principal:** `practica.ipynb`, `data/` (`inventory.csv`, `sales_history.csv`), `analisis/`, `requirements.txt` (mantiene su historial Git propio).

2. **[`Practica_2_SVM_FineTuning_MLflow/`](Practica_2_SVM_FineTuning_MLflow/README.md)**
   - **Tema:** Máquinas de Soporte Vectorial (SVR) — *Fine Tuning* (24 combinaciones), seguimiento en MLflow, evaluación, explicabilidad y Reporte Ejecutivo.
   - **Contenido principal:** `Experimentos_MLflow.ipynb`/`.html`, `Practica2.ipynb`/`.html`, `mlflow.db`, `mlruns/`, `modelos/`, `artefactos_mlflow/`, `data/`, `docs/`, `output/`, `generar_reporte_ejecutivo.py`, `Reporte_Ejecutivo_Prediccion_Demanda_Retail.pdf`, `PMLucero.md`.

3. **[`Practica_3_Examen_Interciclo/`](Practica_3_Examen_Interciclo/README.md)**
   - **Tema:** Examen Interciclo — Machine Learning (RNN, SVM) aplicado en Retail (Actividades 3.1 – 3.7).
   - **Estructura:** `data/`, `notebooks/`, `modelos/`, `artefactos/`, `reportes/`, `feedback_empresas/`.

---

## Cómo Abrir MLflow UI (Práctica 2)

Ejecutar desde la carpeta `Practica_2_SVM_FineTuning_MLflow/` usando el entorno virtual raíz:

```powershell
cd Practica_2_SVM_FineTuning_MLflow
..\.venv\Scripts\python.exe -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

Luego abrir `http://127.0.0.1:5000` en el navegador.
