"""Generador del Reporte Ejecutivo en PDF (2 páginas A4) para el Pitch ante Empresas de Retail.

Lee los datos reales y las métricas registradas en MLflow de Práctica 3, carga el modelo
productivo `models:/Retail_SVR_Optimizado/1`, genera dos figuras ejecutivas claras y
exporta el HTML y PDF corporativo listo para presentar a gerentes y dueños de locales.
"""

import json
import subprocess
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from sklearn.metrics import mean_absolute_percentage_error


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
ART_DIR = BASE_DIR / "artefactos"
MOD_DIR = BASE_DIR / "modelos"
REP_DIR = BASE_DIR / "reportes"
REP_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = BASE_DIR / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
OUT_FIG1 = ART_DIR / "fig_rep1_panorama_temporal.png"
OUT_FIG2 = ART_DIR / "fig_rep2_pronostico_dos_categorias.png"
OUT_HTML = REP_DIR / "Reporte_Ejecutivo_Retail_Pitch.html"
OUT_PDF = REP_DIR / "Reporte_Ejecutivo_Retail_Pitch.pdf"

NAVY = "#484848"
STEEL = "#7c7c7c"
TEAL = "#6b6b6b"
AMBER = "#878787"
SLATE = "#727272"
DARK = "#282828"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def fmt_int(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_dec(val: float, dec: int = 1) -> str:
    s = f"{val:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    df_sales = pd.read_csv(DATA_DIR / "sales_history.csv")
    df_inv = pd.read_csv(DATA_DIR / "inventory.csv")
    df_feat = pd.read_csv(DATA_DIR / "sales_features_p3.csv")
    df_sales["fecha"] = pd.to_datetime(df_sales["fecha_venta"])
    df_feat["fecha"] = pd.to_datetime(df_feat["fecha"])
    df_feat["product_id_str"] = df_feat["product_id"].astype(str)

    with open(MOD_DIR / "modelos_registrados_mlflow.json", encoding="utf-8") as f:
        reg_info = json.load(f)

    m_opt_info = reg_info["Retail_SVR_Optimizado"]
    m_base_info = reg_info["Retail_SVR_Baseline"]
    modelo_opt = mlflow.sklearn.load_model(m_opt_info["uri"])

    # KPIs generales de negocio
    total_unidades = int(df_sales["cantidad_vendida"].sum())
    cat_tot = df_sales.groupby("categoria")["cantidad_vendida"].sum().sort_values(ascending=False)
    top2_cat_pct = (cat_tot.iloc[:2].sum() / total_unidades) * 100.0
    error_pct = float(m_opt_info["MAPE_Test"])
    mejora_rmse_pct = (1.0 - float(m_opt_info["RMSE_Test"]) / float(m_base_info["RMSE_Test"])) * 100.0

    # --------------------------------------------------------------------------
    # FIGURA 1 EJECUTIVA: Panorama Comercial 120 Días (Categorías, Tendencia, Impulsores)
    # --------------------------------------------------------------------------
    fig1 = plt.figure(figsize=(12.6, 4.35), dpi=220)
    gs1 = fig1.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.0], wspace=0.28)
    ax_cat = fig1.add_subplot(gs1[0, 0])
    ax_trd = fig1.add_subplot(gs1[0, 1])
    ax_drv = fig1.add_subplot(gs1[0, 2])

    # Panel A: Ventas por Categoría (% del volumen)
    cat_pct = (cat_tot / total_unidades) * 100.0
    cols_cat = [NAVY, NAVY, STEEL, STEEL, SLATE, SLATE]
    y_c = np.arange(len(cat_tot))
    bars_c = ax_cat.barh(y_c, cat_tot.values, color=cols_cat[:len(cat_tot)], height=0.62)
    ax_cat.set_yticks(y_c)
    ax_cat.set_yticklabels(cat_tot.index, fontsize=8.5, fontweight="bold", color=DARK)
    ax_cat.invert_yaxis()
    ax_cat.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax_cat.set_xlim(0, cat_tot.max() * 1.35)
    for b, v, p in zip(bars_c, cat_tot.values, cat_pct.values):
        ax_cat.text(v + cat_tot.max() * 0.02, b.get_y() + b.get_height() / 2,
                    f"{fmt_int(v/1000)}k ({fmt_dec(p, 1)}%)", va="center", fontsize=7.8, fontweight="bold", color=DARK)
    ax_cat.set_title("Volumen por Categoría (120 días)", fontsize=9.8, fontweight="bold", color=NAVY, loc="left")
    ax_cat.grid(axis="x", alpha=0.3)

    # Panel B: Demanda diaria y media móvil 7 días
    daily = df_sales.groupby("fecha").agg(ventas=("cantidad_vendida", "sum"), hol=("holiday_flag", "max")).reset_index()
    daily["ma7"] = daily["ventas"].rolling(7, min_periods=1).mean()
    ax_trd.plot(daily["fecha"], daily["ventas"], color=STEEL, lw=1.1, alpha=0.6, label="Venta diaria")
    ax_trd.plot(daily["fecha"], daily["ma7"], color=NAVY, lw=2.3, label="Tendencia (7 días)")
    hol_d = daily[daily["hol"] == 1]
    ax_trd.scatter(hol_d["fecha"], hol_d["ventas"], color=AMBER, s=26, zorder=5, label="Feriado")
    ax_trd.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax_trd.xaxis.set_major_locator(mdates.MonthLocator())
    ax_trd.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax_trd.tick_params(labelsize=8.0)
    ax_trd.set_title("Tendencia de Ventas y Picos en Feriados", fontsize=9.8, fontweight="bold", color=NAVY, loc="left")
    ax_trd.legend(loc="upper left", fontsize=7.5, frameon=True, ncol=3)
    ax_trd.grid(alpha=0.3)

    # Panel C: Impulsores de venta promedio (Regular vs Quincena vs Descuento vs Feriado)
    df_sales["es_quincena"] = df_sales["fecha"].dt.day.map(lambda d: 1 if (14 <= d <= 16 or d >= 29 or d == 1) else 0)
    v_reg = df_sales[(df_sales["holiday_flag"] == 0) & (df_sales["es_quincena"] == 0) & (df_sales["discount"] >= 0.90)]["cantidad_vendida"].mean()
    v_qui = df_sales[(df_sales["es_quincena"] == 1) & (df_sales["holiday_flag"] == 0)]["cantidad_vendida"].mean()
    v_dto = df_sales[(df_sales["discount"] < 0.90) & (df_sales["holiday_flag"] == 0)]["cantidad_vendida"].mean()
    v_fer = df_sales[df_sales["holiday_flag"] == 1]["cantidad_vendida"].mean()

    lbls_d = ["Regular", "Quincena", "Dto >=10%", "Feriado"]
    vals_d = [v_reg, v_qui, v_dto, v_fer]
    cols_d = [SLATE, STEEL, TEAL, AMBER]
    bd = ax_drv.bar(lbls_d, vals_d, color=cols_d, width=0.58)
    for b, val in zip(bd, vals_d):
        lift = (val / v_reg - 1.0) * 100.0
        txt = f"{fmt_int(val)}" + (f"\n+{lift:.0f}%" if val != v_reg else "")
        ax_drv.text(b.get_x() + b.get_width() / 2, val + max(vals_d) * 0.025, txt,
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK)
    ax_drv.set_ylim(0, max(vals_d) * 1.27)
    ax_drv.tick_params(axis="x", labelsize=7.8)
    ax_drv.tick_params(axis="y", labelsize=7.8)
    ax_drv.set_title("Impacto en Ventas (Unidades/Día)", fontsize=9.8, fontweight="bold", color=NAVY, loc="left")
    ax_drv.grid(axis="y", alpha=0.3)

    fig1.subplots_adjust(left=0.085, right=0.985, top=0.89, bottom=0.12)
    fig1.savefig(OUT_FIG1, dpi=220)
    plt.close(fig1)

    # --------------------------------------------------------------------------
    # FIGURA 2 EJECUTIVA: Validación 30 días + Proyección 14 días en 2 Categorías
    # --------------------------------------------------------------------------
    TEMP_COLS = [
        "stock_en_momento", "discount", "temperatura",
        "dia_semana", "es_fin_de_semana", "holiday_flag",
        "es_quincena", "sin_dia_sem", "cos_dia_sem",
        "lag_1", "lag_7", "media_movil_7d", "media_movil_14d",
        "product_id_str", "categoria",
    ]
    FECHA_CORTE = pd.Timestamp("2024-05-30")
    test_df = df_feat[df_feat["fecha"] >= FECHA_CORTE].copy().sort_values("fecha")
    test_df["pred"] = np.clip(modelo_opt.predict(test_df[TEMP_COLS]), 0, None)

    def proyectar_14_dias(pid: int) -> pd.DataFrame:
        hist = df_feat[df_feat["product_id"] == pid].sort_values("fecha").copy()
        serie = hist["cantidad_vendida"].tolist()
        meta = df_inv.set_index("product_id").loc[pid]
        last_date = hist["fecha"].max()
        rows_proj = []
        for step in range(1, 15):
            f_next = last_date + pd.Timedelta(days=step)
            dow = int(f_next.dayofweek)
            dom = int(f_next.day)
            x_row = pd.DataFrame([{
                "stock_en_momento": float(meta["stock_actual"]),
                "discount": 1.0,
                "temperatura": float(hist["temperatura"].tail(7).mean()),
                "dia_semana": dow,
                "es_fin_de_semana": int(dow >= 5),
                "holiday_flag": 0,
                "es_quincena": 1 if (14 <= dom <= 16 or dom >= 29 or dom == 1) else 0,
                "sin_dia_sem": float(np.sin(2 * np.pi * dow / 7.0)),
                "cos_dia_sem": float(np.cos(2 * np.pi * dow / 7.0)),
                "lag_1": float(serie[-1]),
                "lag_7": float(serie[-7]),
                "media_movil_7d": float(np.mean(serie[-7:])),
                "media_movil_14d": float(np.mean(serie[-14:])),
                "product_id_str": str(pid),
                "categoria": str(meta["categoria"]),
            }])
            p_val = max(0.0, float(modelo_opt.predict(x_row[TEMP_COLS])[0]))
            serie.append(p_val)
            rows_proj.append({"fecha": f_next, "pred": p_val})
        return pd.DataFrame(rows_proj)

    pares = [
        (4, "Cable HDMI Alta Velocidad 4K", "Accesorios (Alta Rotación)"),
        (70, "Monitor LG Full HD 24\"", "Computación (Alto Valor)"),
    ]

    fig2, axes2 = plt.subplots(2, 1, figsize=(12.6, 5.2), dpi=220, sharex=True)
    resumen_cat = {}
    for ax, (pid, nom, cat_lbl) in zip(axes2, pares):
        sub = test_df[test_df["product_id"] == pid].sort_values("fecha")
        proj = proyectar_14_dias(pid)
        mape_p = mean_absolute_percentage_error(sub["cantidad_vendida"], sub["pred"]) * 100.0
        prec_p = 100.0 - mape_p
        proj_tot_14 = float(proj["pred"].sum())
        resumen_cat[pid] = {"prec": prec_p, "mape": mape_p, "proj_14d": proj_tot_14}

        ax.plot(sub["fecha"], sub["cantidad_vendida"], color=NAVY, lw=2.1, marker="o", ms=3.8, label="Ventas simuladas (30 días)")
        ax.plot(sub["fecha"], sub["pred"], color=STEEL, lw=1.9, linestyle="--", marker="s", ms=3.2,
                label=f"Estimación (error medio: {fmt_dec(mape_p, 1)}%)")

        # Continuidad visual al primer día proyectado
        x_p = pd.concat([sub["fecha"].iloc[-1:], proj["fecha"]])
        y_p = np.concatenate([[sub["pred"].iloc[-1]], proj["pred"].values])
        band = y_p * (mape_p / 100.0)
        ax.fill_between(x_p, y_p - band, y_p + band, color=TEAL, alpha=0.14, label="Banda ilustrativa (±error medio)")
        ax.plot(x_p, y_p, color=TEAL, lw=2.1, linestyle="-.", marker="D", ms=3.5,
                label=f"Proyección Próximos 14 Días ({fmt_int(proj_tot_14)} u)")

        ax.axvline(sub["fecha"].max(), color=DARK, linestyle=":", lw=1.2)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_int(v)))
        ax.set_ylabel("Unidades/día", fontsize=8.5, fontweight="semibold", color=DARK)
        ax.set_title(f"{nom}  —  Categoría: {cat_lbl}", fontsize=9.8, fontweight="bold", color=NAVY, loc="left")
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", ncol=4)
        ax.grid(alpha=0.3)

    axes2[-1].xaxis.set_major_locator(mdates.DayLocator(interval=4))
    axes2[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes2[-1].tick_params(axis="x", labelsize=8.0)
    fig2.tight_layout()
    fig2.savefig(OUT_FIG2, dpi=220)
    plt.close(fig2)

    # --------------------------------------------------------------------------
    # HTML CORPORATIVO DE 2 PÁGINAS A4
    # --------------------------------------------------------------------------
    fig1_rel = "../artefactos/fig_rep1_panorama_temporal.png"
    fig2_rel = "../artefactos/fig_rep2_pronostico_dos_categorias.png"

    html_str = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Reporte Ejecutivo — Pronóstico Inteligente de Demanda en Retail</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 210mm;
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    background: #ffffff;
    color: #282828;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    padding: 10mm 12mm 8mm 12mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    page-break-after: always;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}

  /* Encabezado */
  .header {{
    border-bottom: 2.5px solid #484848;
    padding-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .header h1 {{
    font-size: 13pt;
    font-weight: 800;
    color: #484848;
    line-height: 1.15;
  }}
  .header .sub {{
    font-size: 8.5pt;
    color: #535353;
    margin-top: 2px;
    font-weight: 500;
  }}
  .header-meta {{
    text-align: right;
    font-size: 7.6pt;
    color: #727272;
    line-height: 1.3;
    white-space: nowrap;
  }}
  .header-meta strong {{
    color: #484848;
    display: block;
    font-size: 8.1pt;
  }}

  /* KPIs */
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
  }}
  .kpi-card {{
    background: #fafafa;
    border: 1px solid #d3d3d3;
    border-left: 4px solid #484848;
    padding: 7px 9px;
  }}
  .kpi-card.teal {{
    border-left-color: #6b6b6b;
  }}
  .kpi-card.steel {{
    border-left-color: #7c7c7c;
  }}
  .kpi-val {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #484848;
    line-height: 1.1;
  }}
  .kpi-card.teal .kpi-val {{
    color: #6b6b6b;
  }}
  .kpi-lbl {{
    font-size: 7.2pt;
    font-weight: 700;
    color: #535353;
    text-transform: uppercase;
    margin-top: 3px;
  }}

  /* Bloques de texto corto */
  .two-cols {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  .card {{
    border: 1px solid #d3d3d3;
    border-top: 2.5px solid #484848;
    padding: 7px 9px;
    background: #ffffff;
  }}
  .card.teal {{
    border-top-color: #6b6b6b;
  }}
  .card-title {{
    font-size: 8.8pt;
    font-weight: 800;
    color: #484848;
    text-transform: uppercase;
    margin-bottom: 5px;
  }}
  .card.teal .card-title {{
    color: #6b6b6b;
  }}
  ul.bullets {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 4.5px;
  }}
  ul.bullets li {{
    font-size: 8.2pt;
    line-height: 1.28;
    padding-left: 11px;
    position: relative;
  }}
  ul.bullets li::before {{
    content: "•";
    position: absolute;
    left: 0;
    top: 0;
    color: #484848;
    font-weight: 900;
  }}

  /* Contenedor de figura */
  .fig-box {{
    border: 1px solid #d3d3d3;
    padding: 5px 6px;
    background: #ffffff;
  }}
  .fig-caption {{
    font-size: 7.8pt;
    color: #535353;
    margin-top: 4px;
    line-height: 1.25;
  }}
  .fig-box img {{
    width: 100%;
    height: auto;
    display: block;
  }}

  /* Decisiones y Piloto */
  .actions-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 9px;
  }}
  .action-box {{
    background: #fafafa;
    border: 1px solid #d3d3d3;
    border-top: 2.5px solid #484848;
    padding: 6px 8px;
    font-size: 8pt;
    line-height: 1.28;
  }}
  .action-box strong {{
    color: #484848;
    display: block;
    font-size: 8.3pt;
    margin-bottom: 2px;
  }}

  .pilot-banner {{
    background: #f8f8f8;
    border: 1px solid #d8d8d8;
    border-left: 5px solid #6b6b6b;
    padding: 8px 11px;
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 12px;
    align-items: center;
  }}
  .pilot-banner h3 {{
    font-size: 9.4pt;
    font-weight: 800;
    color: #6b6b6b;
    margin-bottom: 3px;
  }}
  .pilot-banner p {{
    font-size: 8pt;
    line-height: 1.32;
    color: #282828;
  }}
  .pilot-steps {{
    font-size: 7.8pt;
    line-height: 1.35;
    color: #282828;
    background: #ffffff;
    border: 1px solid #d3d3d3;
    padding: 6px 8px;
  }}

  .footer {{
    display: flex;
    justify-content: space-between;
    font-size: 7.1pt;
    color: #727272;
    border-top: 1px solid #d3d3d3;
    padding-top: 4px;
  }}

body {{font-family: Calibri, Arial, sans-serif; color:#2d2d2d}}
.header,.f-header {{border-bottom:1.5pt solid #6f6f6f}}
.header h1,.f-header h2 {{font-family:Georgia,serif;font-size:19pt;font-weight:normal;color:#323232;text-transform:none;letter-spacing:-.35pt}}
.header .sub,.f-header .sub {{color:#585858;font-size:9pt}}
.kpi-card,.kpi-card.steel,.kpi-card.teal,.action-box,.card,.card.teal,.fig-box,.f-sec,.section {{background:white;border:none;border-radius:0;box-shadow:none}}
.kpi-card,.kpi-card.steel,.kpi-card.teal {{text-align:left;border-top:1pt solid #a8a8a8;padding:5px 3px}}
.kpi-val,.kpi-card .kpi-val {{font-family:Georgia,serif;color:#4f4f4f;font-weight:normal}}
.card,.card.teal,.action-box {{border-top:1px solid #b9b9b9;padding-left:0;padding-right:5px}}
.card-title,.action-box strong,.f-sec-title,.sec-title,.steel .sec-title,.steel .f-sec-title,.f-sec.steel .f-sec-title,.section.steel .sec-title {{font-family:Georgia,serif;background:#fff;color:#4d4d4d;border:0;border-bottom:1px solid #afafaf;border-radius:0;text-transform:none;letter-spacing:0;font-weight:bold}}
.f-ans,.warn-box,.pilot-banner,.meta-strip {{background:#f0f0f0;color:#2e2e2e;border:0;border-radius:0}}
.pilot-banner * {{color:#2e2e2e!important}}
.f-kv,.fig-caption {{background:transparent;border:0;border-radius:0}}
.f-likert thead th,.emp-table thead th,table thead th {{background:#e8e8e8;color:#363636}}
.footer,.f-footer {{border-color:#a5a5a5;color:#5e5e5e}}
body,body * {{color:#000!important}} .sec-title,.f-sec-title,.header,.f-header,th,.pilot-banner,.kpi-card {{background:white!important}} </style>
</head>
<body>

<!-- ==================== PÁGINA 1 ==================== -->
<div class="page">
  <div class="header">
    <div>
      <h1>¿Cuánto conviene pedir para la próxima semana?</h1>
      <div class="sub">Un ejemplo con ventas simuladas de diez productos para planificar compras y promociones</div>
    </div>
    <div class="header-meta">
      <strong>Horizonte analizado: 120 días</strong>
      6 Categorías • 10 Productos • Validación 30 días
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-val">{fmt_int(total_unidades)} u</div>
      <div class="kpi-lbl">Volumen analizado (120 días)</div>
    </div>
    <div class="kpi-card steel">
      <div class="kpi-val">{fmt_dec(top2_cat_pct, 1)} %</div>
      <div class="kpi-lbl">De las unidades vendidas en las dos categorías principales</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">{fmt_dec(error_pct, 1)} %</div>
      <div class="kpi-lbl">Error porcentual medio en los últimos 30 días</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">-{fmt_dec(mejora_rmse_pct, 1)} %</div>
      <div class="kpi-lbl">Menor error cuadrático (RMSE) frente al modelo inicial</div>
    </div>
  </div>

  <div class="two-cols">
    <div class="card">
      <div class="card-title">¿Dónde se complica el pedido?</div>
      <ul class="bullets">
        <li><b>Quiebres de stock en días pico:</b> Cuando un producto líder se agota en feriado o fin de semana, se pierde venta directa y clientes.</li>
        <li><b>Sobrestock innecesario:</b> Comprar sin diferenciar productos de alta y baja rotación inmoviliza capital en bodega.</li>
        <li><b>Promociones a ciegas:</b> Aplicar descuentos sin estimar cuánto sube la demanda puede dejar la percha vacía antes de que termine la oferta.</li>
      </ul>
    </div>
    <div class="card teal">
      <div class="card-title">Cómo preparar el pedido</div>
      <ul class="bullets">
        <li><b>Pronóstico diario por producto:</b> Estima cuántas unidades se venderán mañana y los próximos 14 días.</li>
        <li><b>Factores reales del comercio:</b> Considera día de semana, quincenas, feriados, promociones y tendencia reciente.</li>
        <li><b>Revisión de existencias:</b> Compare la venta prevista hasta la próxima entrega con las unidades disponibles y los pedidos en camino.</li>
      </ul>
    </div>
  </div>

  <div class="fig-box">
    <img src="{fig1_rel}" alt="Panorama Comercial y Temporal de 120 Días">
    <div class="fig-caption">
      <b>Figura 1.</b> Panorama comercial de 120 días: (Izq.) Concentración Pareto por categoría; (Centro) Evolución diaria y picos en feriados; (Der.) Cuánto aumenta la demanda promedio en quincenas, campañas de descuento y feriados respecto a un día regular.
    </div>
  </div>

  <div class="actions-row">
    <div class="action-box">
      <strong>Antes de comprar</strong>
      Revise qué productos suelen venderse más en quincena y si el próximo pedido llega a tiempo.
    </div>
    <div class="action-box">
      <strong>Al preparar una oferta</strong>
      Compare las ventas previstas con y sin descuento y compruebe si hay unidades para cubrir la promoción.
    </div>
    <div class="action-box">
      <strong>Para probarlo en su local</strong>
      Podemos empezar con el registro de caja. Necesitamos la fecha, el producto y las unidades vendidas.
    </div>
  </div>

  <div class="footer">
    <span>Universidad Politécnica Salesiana • Equipo de Analítica Aplicada al Retail</span>
    <span>Página 1 / 2 — Panorama Comercial y Propuesta de Valor</span>
  </div>
</div>

<!-- ==================== PÁGINA 2 ==================== -->
<div class="page">
  <div class="header">
    <div>
      <h1>Dos productos, dos decisiones de compra</h1>
      <div class="sub">Comparamos las estimaciones con 30 días de ventas simuladas y proyectamos las dos semanas siguientes.</div>
    </div>
    <div class="header-meta">
      <strong>Prueba con datos simulados</strong>
      Error porcentual medio: {fmt_dec(error_pct, 1)} %
    </div>
  </div>

  <div class="fig-box">
    <img src="{fig2_rel}" alt="Validación y Proyección en Dos Categorías Distintas">
    <div class="fig-caption">
      <b>Figura 2.</b> Las líneas comparan las ventas simuladas con la estimación diaria. Después de la línea vertical se muestran 14 días proyectados sin descuentos ni feriados. <b>Cable HDMI 4K</b> (Accesorios, alta rotación, error medio {fmt_dec(resumen_cat[4]['mape'], 1)}%) y <b>Monitor LG 24"</b> (Computación, mayor valor, error medio {fmt_dec(resumen_cat[70]['mape'], 1)}%).
    </div>
  </div>

  <div class="two-cols">
    <div class="card">
      <div class="card-title">Cómo leer los resultados</div>
      <ul class="bullets">
        <li><b>Al comparar los dos artículos:</b> El cable se vende en mayor volumen. Para el monitor, una compra de más deja más dinero inmovilizado por unidad.</li>
        <li><b>Fechas que conviene revisar:</b> El cálculo tiene en cuenta si el día cae en fin de semana, quincena o feriado.</li>
        <li><b>¿Cuánto suele variar la estimación?</b> Reporta error porcentual (<b>{fmt_dec(float(m_opt_info['MAPE_Test']), 1)} %</b>), unidades por pedir y venta proyectada en dólares.</li>
      </ul>
    </div>
    <div class="card teal">
      <div class="card-title">Qué revisar con el equipo</div>
      <ul class="bullets">
        <li><b>Compras:</b> Revise las categorías de mayor salida antes de cada feriado, según el plazo de entrega del proveedor.</li>
        <li><b>Bodega / Almacén:</b> Activar alertas tempranas cuando el stock caiga por debajo de la demanda proyectada a 7 días.</li>
        <li><b>Ventas / Marketing:</b> Programar promociones dirigidas en categorías de rotación media verificando disponibilidad previa.</li>
      </ul>
    </div>
  </div>

  <div class="pilot-banner">
    <div>
      <h3>Una prueba sin costo con sus productos</h3>
      <p>
        Buscamos empresas de retail interesadas en validar esta herramienta con sus propios datos históricos (de forma confidencial y anonimizada). A cambio de su retroalimentación y una muestra histórica, entregamos un <b>diagnóstico personalizado de sus productos clave y proyección de demanda</b>.
      </p>
    </div>
    <div class="pilot-steps">
      <b>¿Qué necesitamos para probarlo?</b><br>
      1. Exportación simple (Excel/CSV de 3 a 6 meses).<br>
      2. Columnas mínimas: fecha, producto/SKU y unidades.<br>
      3. Reunión breve (15 min) para validar resultados.
    </div>
  </div>

  <div class="footer">
    <span>Universidad Politécnica Salesiana • Aprendizaje Automático</span>
    <span>Página 2 / 2 — Validación por Categorías y Propuesta de Piloto</span>
  </div>
</div>

</body>
</html>
"""

    OUT_HTML.write_text(html_str, encoding="utf-8")
    print("HTML generado:", OUT_HTML)

if __name__ == "__main__":
    main()
