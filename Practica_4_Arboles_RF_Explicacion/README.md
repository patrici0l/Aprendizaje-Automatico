# Práctica 4 · Random Forest y explicación de predicciones

Usamos ventas simuladas de la práctica 3 para comparar dos modelos de predicción de demanda. Después mostramos qué variables influyeron en las estimaciones del Random Forest.

## Orden de ejecución

Selecciona el entorno virtual del repositorio como kernel y ejecuta los cuadernos en este orden.

1. **[Implementación de Random Forest](01_Implementacion_Random_Forest.ipynb).** Resuelve el ejercicio de impureza, ajusta 36 configuraciones de Random Forest con validación temporal y registra en MLflow el bosque elegido. Luego reentrena el SVR lineal de la práctica 3 y compara ambos modelos.
2. **[Predicción y XAI](02_Prediccion_y_XAI.ipynb).** Carga el bosque registrado por el primer cuaderno. Muestra las reglas de un árbol, revisa la importancia de las variables y usa SHAP para explicar las predicciones del cable HDMI y la PlayStation 5.

Los cuadernos usan el [CSV de la práctica 3](../Practica_3_Examen_Interciclo/data/sales_features_p3.csv). La carpeta de artefactos guarda los gráficos, las métricas y la referencia al modelo que necesita el segundo cuaderno.

## Resultado de la comparación

Ambos modelos se entrenaron con los mismos **760 registros** hasta el **29 de mayo de 2024**. Se evaluaron con los mismos **300 registros**, del **30 de mayo al 28 de junio de 2024**.

| Modelo | RMSE en prueba | Error porcentual medio |
|---|---:|---:|
| Random Forest · 20 árboles, profundidad 8 | 352,35 unidades | 9,74 % |
| SVR lineal · C = 5 | **259,69 unidades** | **8,09 %** |

El bosque se eligió por su desempeño en validación temporal. En la prueba compartida, el **SVR lineal** obtuvo el menor error en unidades y en porcentaje. [Resultados de la comparación](artefactos_p4/comparacion_rf_svr.csv).
