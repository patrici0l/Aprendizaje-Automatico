"""Generador del dataset sintético ajustado para la Práctica 3 (Examen Interciclo).

Parte del catálogo real y las escalas de FreshRetailNet-50K usadas en la Práctica 2,
ampliando el horizonte a 120 días continuos (1.200 registros = 10 productos x 120 días)
con dinámica temporal realista (inercia diaria/semanal, quincenas, feriados, campañas
de descuento, temperatura y reposición de inventario).
"""

from pathlib import Path
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BASE_DIR.parent
SRC_INV = ROOT_DIR / "Practica_2_SVM_FineTuning_MLflow" / "data" / "inventory.csv"
SRC_SALES = ROOT_DIR / "Practica_2_SVM_FineTuning_MLflow" / "data" / "sales_history.csv"

OUT_DIR = BASE_DIR / "data"
OUT_INV = OUT_DIR / "inventory.csv"
OUT_SALES = OUT_DIR / "sales_history.csv"

SEED = 42
N_DAYS = 120
START_DATE = "2024-03-01"

# Precios unitarios referenciales (USD) y punto de reorden base por product_id
PRODUCT_COMMERCIAL_META = {
    4:   {"precio_unitario_usd": 9.50,   "punto_reorden": 180},   # Cable HDMI 4K
    18:  {"precio_unitario_usd": 5.00,   "punto_reorden": 90},    # Chip SIM Prepago
    19:  {"precio_unitario_usd": 24.90,  "punto_reorden": 120},   # Cargador USB-C 65W
    21:  {"precio_unitario_usd": 39.00,  "punto_reorden": 75},    # Audífonos AKG Pro
    38:  {"precio_unitario_usd": 54.00,  "punto_reorden": 55},    # Parlante Bluetooth
    70:  {"precio_unitario_usd": 179.00, "punto_reorden": 110},   # Monitor LG 24"
    72:  {"precio_unitario_usd": 229.00, "punto_reorden": 25},    # Tablet Galaxy Tab A10
    117: {"precio_unitario_usd": 999.00, "punto_reorden": 65},    # iPhone Pro Max
    190: {"precio_unitario_usd": 549.00, "punto_reorden": 35},    # Consola PS5
    194: {"precio_unitario_usd": 1290.00,"punto_reorden": 20},    # Laptop Gamer Lenovo
}

# Feriados representativos del período Marzo - Junio 2024
HOLIDAY_DATES = {
    "2024-03-29", "2024-03-30", "2024-03-31",  # Semana Santa
    "2024-05-01",                              # Día del Trabajo
    "2024-05-12",                              # Día de la Madre
    "2024-05-24", "2024-05-25",                # Batalla de Pichincha / fin de semana largo
    "2024-06-16",                              # Día del Padre
}


def generar_dataset():
    """Genera los archivos inventory.csv y sales_history.csv ajustados."""
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_inv_base = pd.read_csv(SRC_INV)
    df_sales_base = pd.read_csv(SRC_SALES)

    # Estadísticas base por producto desde FreshRetailNet-50K (Práctica 2)
    base_stats = (
        df_sales_base.groupby("product_id")["cantidad_vendida"]
        .agg(["mean", "std", "min", "max"])
        .to_dict("index")
    )

    # 1. Enriquecer inventario con precio unitario y punto de reorden
    inv_out = df_inv_base.copy()
    inv_out["precio_unitario_usd"] = inv_out["product_id"].map(
        lambda pid: PRODUCT_COMMERCIAL_META[int(pid)]["precio_unitario_usd"]
    )
    inv_out["punto_reorden"] = inv_out["product_id"].map(
        lambda pid: PRODUCT_COMMERCIAL_META[int(pid)]["punto_reorden"]
    )
    # Ajustar stock actual con valores coherentes de fin de período
    inv_out["stock_actual"] = [
        215, 110, 145, 92, 68, 128, 34, 79, 41, 24
    ]
    inv_out.to_csv(OUT_INV, index=False, encoding="utf-8")

    # 2. Construir calendario continuo de 120 días
    fechas = pd.date_range(start=START_DATE, periods=N_DAYS, freq="D")

    # Temperatura diaria realista (oscilación suave + ruido)
    t_idx = np.arange(N_DAYS)
    temp_base = 17.5 + 2.2 * np.sin(2 * np.pi * t_idx / 45.0) + rng.normal(0, 0.55, N_DAYS)

    # Efecto multiplicativo por día de la semana (0=Lun .. 6=Dom)
    dow_mult = {0: 0.86, 1: 0.90, 2: 0.94, 3: 0.98, 4: 1.12, 5: 1.28, 6: 1.22}

    registros = []
    for _, row in inv_out.iterrows():
        pid = int(row["product_id"])
        nombre = row["nombre"]
        categoria = row["categoria"]
        stats = base_stats[pid]

        # Nivel base diario calibrado ligeramente por debajo de la media para permitir picos de feriado/promo
        nivel_base = stats["mean"] * 0.80
        # Elasticidad al descuento según categoría
        elasticidad = 2.6 if categoria in ("Accesorios", "Audio", "Videojuegos") else 1.9

        # Inicializar historial para generar inercia temporal (AR1 + estacionalidad semanal)
        prev_sales = nivel_base
        weekly_history = [nivel_base] * 7
        stock_actual = max(40, int(row["punto_reorden"] * 1.6))

        # Ventana promocional específica por producto (2 campañas de 5-7 días)
        promo_start_1 = int(rng.integers(15, 45))
        promo_start_2 = int(rng.integers(72, 105))

        for i, fecha in enumerate(fechas):
            fecha_str = fecha.strftime("%Y-%m-%d")
            dow = fecha.dayofweek
            dom = fecha.day
            holiday = 1 if fecha_str in HOLIDAY_DATES else 0
            es_quincena = 1 if (14 <= dom <= 16 or dom >= 29 or dom == 1) else 0

            # Descuento promocional (1.0 = precio lleno; 0.78 = 22% dto.)
            if (promo_start_1 <= i < promo_start_1 + 6) or (promo_start_2 <= i < promo_start_2 + 6):
                discount = round(float(rng.choice([0.78, 0.80, 0.85])), 3)
            elif holiday == 1 and rng.random() < 0.65:
                discount = round(float(rng.choice([0.85, 0.88, 0.90])), 3)
            else:
                discount = round(float(rng.choice([0.95, 1.0, 1.0, 1.0])), 3)

            temp = round(float(temp_base[i] + rng.normal(0, 0.2)), 2)

            # Tendencia comercial suave (+10% gradual hacia junio)
            trend_mult = 1.0 + 0.10 * (i / (N_DAYS - 1))
            # Impulso de fin de semana, quincena, feriado y descuento
            cal_mult = dow_mult[dow]
            quincena_mult = 1.18 if es_quincena else 1.0
            hol_mult = 1.85 if holiday == 1 else 1.0
            disc_mult = (1.0 / discount) ** elasticidad
            temp_mult = 1.0 + 0.015 * (temp - 17.5)

            # Componente exógena esperada + inercia temporal (lag 1 y lag 7)
            demanda_exogena = nivel_base * trend_mult * cal_mult * quincena_mult * hol_mult * disc_mult * temp_mult
            lag7_val = weekly_history[-7]
            demanda_media = 0.62 * demanda_exogena + 0.22 * prev_sales + 0.16 * lag7_val

            # Ruido multiplicativo moderado (cv ~ 8%)
            ruido = rng.normal(1.0, 0.075)
            cantidad = max(int(round(demanda_media * ruido)), max(3, int(stats["min"] * 0.7)))

            # Simular stock en tienda en el momento (con reposición periódica)
            if i % 7 == 0 or stock_actual < int(row["punto_reorden"] * 0.45):
                stock_actual += int(rng.integers(int(row["punto_reorden"] * 0.8), int(row["punto_reorden"] * 1.9)))
            stock_momento = max(5, int(stock_actual + rng.integers(-12, 15)))
            # Consumo proporcional de stock en bodega de tienda
            consumo = max(3, int(round(stock_momento * rng.uniform(0.10, 0.35))))
            stock_actual = max(5, stock_momento - consumo)

            registros.append({
                "product_id": pid,
                "nombre": nombre,
                "categoria": categoria,
                "fecha_venta": fecha_str,
                "cantidad_vendida": cantidad,
                "stock_en_momento": stock_momento,
                "discount": discount,
                "holiday_flag": holiday,
                "temperatura": temp,
            })

            prev_sales = cantidad
            weekly_history.append(cantidad)

    df_out = pd.DataFrame(registros)

    # Verificaciones de integridad
    assert df_out.isna().sum().sum() == 0, "Existen valores nulos en el dataset generado."
    assert df_out.duplicated(subset=["product_id", "fecha_venta"]).sum() == 0, "Existen duplicados producto-fecha."
    assert len(df_out) == len(inv_out) * N_DAYS, "Cantidad de filas inesperada."

    df_out.to_csv(OUT_SALES, index=False, encoding="utf-8")

    print(f"Dataset generado exitosamente en: {OUT_DIR}")
    print(f" - {OUT_INV.name}: {len(inv_out)} productos, columnas={list(inv_out.columns)}")
    print(f" - {OUT_SALES.name}: {len(df_out)} registros ({df_out['fecha_venta'].min()} a {df_out['fecha_venta'].max()})")
    print(f" - Nulos: {int(df_out.isna().sum().sum())} | Duplicados: {int(df_out.duplicated(['product_id', 'fecha_venta']).sum())}")
    print("\nResumen por producto:")
    resumen = df_out.groupby(["product_id", "nombre", "categoria"])["cantidad_vendida"].agg(["count", "mean", "min", "max"])
    print(resumen.to_string())


if __name__ == "__main__":
    generar_dataset()
