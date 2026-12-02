import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker

# ==============================================================================
# 1. CARGA DE DATOS REALES Y MODELO DE ESTIMACIÓN
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_SALES = os.path.join(BASE_DIR, "data", "sales_history.csv")
DATA_INV = os.path.join(BASE_DIR, "data", "inventory.csv")
MODELO_MEJOR_PKL = os.path.join(BASE_DIR, "modelos", "Rank_01_SVR_poly_C5.0.pkl")

OUT_FIG1 = os.path.join(BASE_DIR, "artefactos_mlflow", "fig1_ejecutivo_ventas_categorias.png")
OUT_FIG2 = os.path.join(BASE_DIR, "artefactos_mlflow", "fig2_ejecutivo_solucion_modelo.png")
OUT_HTML = os.path.join(BASE_DIR, "Reporte_Ejecutivo_Prediccion_Demanda_Retail.html")


def fmt_int(val):
    """Formatea un entero con separador de miles '.'."""
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_dec(val, dec=1):
    """Formatea un decimal con coma decimal y punto de miles."""
    s = f"{val:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_k(val, dec=1):
    """Formatea valores en miles (ej. 85,7k) para etiquetas de serie semanal."""
    return f"{fmt_dec(val / 1000.0, dec)}k"


df_sales = (
    pd.read_csv(DATA_SALES)
    .dropna()
    .drop_duplicates(["product_id", "fecha_venta"])
    .sort_values(["product_id", "fecha_venta"])
    .reset_index(drop=True)
)
df_inv = pd.read_csv(DATA_INV)

df_sales["fecha"] = pd.to_datetime(df_sales["fecha_venta"])
df_sales["dia_semana"] = df_sales["fecha"].dt.dayofweek
df_sales["es_fin_de_semana"] = (df_sales["dia_semana"] >= 5).astype(int)

FEATURES = [
    "stock_en_momento", "discount", "temperatura",
    "dia_semana", "es_fin_de_semana", "holiday_flag",
    "product_id", "categoria"
]
X_all = df_sales[FEATURES].assign(product_id=df_sales["product_id"].astype(str))
with open(MODELO_MEJOR_PKL, "rb") as f:
    modelo_mejor = pickle.load(f)

df_sales["pred"] = modelo_mejor.predict(X_all)

# ==============================================================================
# 2. CÁLCULOS COMERCIALES DE 30 DÍAS (ABRIL) Y PARETO 80/20
# ==============================================================================
df_abr = df_sales[(df_sales["fecha"] >= "2024-04-01") & (df_sales["fecha"] <= "2024-04-30")].copy()

cat_stats = (
    df_abr.groupby("categoria")
    .agg(total_ventas=("cantidad_vendida", "sum"), prom_diario=("cantidad_vendida", "mean"))
    .reset_index()
    .sort_values("total_ventas", ascending=False)
)
total_abr = int(cat_stats["total_ventas"].sum())
cat_stats["pct"] = cat_stats["total_ventas"] / total_abr * 100.0
cat_order = cat_stats["categoria"].tolist()
cat_pct_map = dict(zip(cat_stats["categoria"], cat_stats["pct"]))
top2_cat_pct = float(cat_stats["pct"].iloc[:2].sum())

prod_stats = (
    df_abr.groupby(["categoria", "product_id", "nombre"])
    .agg(total_ventas=("cantidad_vendida", "sum"))
    .reset_index()
)
prod_stats["cat_rank"] = prod_stats["categoria"].map({c: i for i, c in enumerate(cat_order)})
prod_stats = prod_stats.sort_values(["cat_rank", "total_ventas"], ascending=[True, False]).reset_index(drop=True)

# Pareto en 4 bloques claros (Top 3 + Resto de 7 productos)
pareto_all = prod_stats.sort_values("total_ventas", ascending=False).reset_index(drop=True)
top3_rows = pareto_all.iloc[:3]
otros_vol = int(pareto_all.iloc[3:]["total_ventas"].sum())

pareto_4_labels = [
    "Cable HDMI\n4K",
    'Monitor LG\n24"',
    "Cargador\n65W",
    "Otros 7\nprod.",
]
pareto_4_vals = [int(v) for v in top3_rows["total_ventas"].tolist()] + [otros_vol]
pareto_4_cum = np.cumsum(pareto_4_vals) / total_abr * 100.0
top3_pct = float(pareto_4_cum[2])

# Impulsores de demanda en los 30 días de Abril y sensibilidad al descuento
hol_abr = df_abr.groupby("holiday_flag")["cantidad_vendida"].mean()
hol_ratio = float(hol_abr[1] / hol_abr[0])
hol_lift_pct = (hol_ratio - 1.0) * 100.0


def pred_sample(pid, stock, discount=1.0, temp=18.0, dia_sem=5, feriado=0):
    """Estima la demanda diaria para un escenario comercial puntual."""
    cat = df_inv.loc[df_inv["product_id"] == pid, "categoria"].values[0]
    x_new = pd.DataFrame([{
        "stock_en_momento": stock, "discount": discount, "temperatura": temp,
        "dia_semana": dia_sem, "es_fin_de_semana": int(dia_sem >= 5),
        "holiday_flag": feriado, "product_id": str(pid), "categoria": cat
    }])
    return float(modelo_mejor.predict(x_new)[0])


base_p38 = pred_sample(38, 100, 1.00)
promo_p38 = pred_sample(38, 100, 0.80)
elasticidad_pct = (promo_p38 / base_p38 - 1.0) * 100.0

# ==============================================================================
# 3. SERIES SEMANALES: ABRIL (S1-S4) Y PROYECCIÓN MAYO (S5-S8)
# ==============================================================================
df_8w = df_sales[(df_sales["fecha"] >= "2024-04-01") & (df_sales["fecha"] <= "2024-05-26")].copy()
df_8w["sem"] = ((df_8w["fecha"] - pd.Timestamp("2024-04-01")).dt.days // 7) + 1

# Total 10 productos
w_tot = (
    df_8w.groupby("sem")
    .agg(real=("cantidad_vendida", "sum"), pred=("pred", "sum"))
    .reset_index()
)
w_tot["err_pct"] = np.abs(w_tot["pred"] - w_tot["real"]) / w_tot["real"] * 100.0
tot_hist = w_tot[w_tot["sem"] <= 4].copy()
tot_proj = w_tot[w_tot["sem"] >= 5].copy()
mape_abr_tot = float(tot_hist["err_pct"].mean())
prec_abr_tot = 100.0 - mape_abr_tot
err_s4_tot = float(tot_hist.iloc[-1]["err_pct"])
proj_total_may = float(tot_proj["pred"].sum())

# Producto Líder: Cable HDMI 4K (ID 4)
w_p4 = (
    df_8w[df_8w["product_id"] == 4]
    .groupby("sem")
    .agg(real=("cantidad_vendida", "sum"), pred=("pred", "sum"))
    .reset_index()
)
w_p4["err_pct"] = np.abs(w_p4["pred"] - w_p4["real"]) / w_p4["real"] * 100.0
p4_hist = w_p4[w_p4["sem"] <= 4].copy()
p4_proj = w_p4[w_p4["sem"] >= 5].copy()
mape_abr_p4 = float(p4_hist["err_pct"].mean())
prec_abr_p4 = 100.0 - mape_abr_p4
proj_p4_may = float(p4_proj["pred"].sum())
pct_p4_abr = float(df_abr.loc[df_abr["product_id"] == 4, "cantidad_vendida"].sum() / total_abr * 100.0)

# ==============================================================================
# 4. PALETA CORPORATIVA SOBRIA (TEXTOS Y TÍTULOS EN NEGRO)
# ==============================================================================
BLACK = "#000000"
DARK_SUB = "#222222"
NAVY = "#1B365D"
STEEL = "#3B82B6"
STEEL_MUTED = "#5A7D9A"
SLATE = "#7A8B9C"
GRAY_BAR = "#B8C2CC"
TEAL = "#0F766E"
GRID_GRAY = "#CBD5E1"

CAT_BAR_COLORS = {
    "Accesorios": NAVY,
    "Computación": NAVY,
    "Telefonía": STEEL_MUTED,
    "Audio": STEEL_MUTED,
    "Videojuegos": SLATE,
    "Tablets": SLATE,
}


def clean_prod_name(name):
    return (
        name.replace("Alta Velocidad ", "")
        .replace("Alta Gama ", "")
        .replace("Full HD 24 pulg", '24"')
        .replace("Smartphone ", "")
        .replace("Apple ", "")
        .replace("Tablet ", "")
        .replace("Galaxy ", "")
        .replace("Sony ", "")
        .replace("por Cable ", "")
        .replace("BLUE Bass", "Bass")
        .replace("Prepago 4G/5G", "4G/5G")
        .replace("Rápido ", "")
    )


plt.rcParams["font.sans-serif"] = ["Segoe UI", "Calibri", "Arial", "DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#999999"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["text.color"] = BLACK
plt.rcParams["axes.labelcolor"] = BLACK
plt.rcParams["xtick.color"] = BLACK
plt.rcParams["ytick.color"] = BLACK

# ==============================================================================
# 5. FIGURA 1: VENTAS POR CATEGORÍA, PARETO 80/20 E IMPULSORES (30 DÍAS)
# ==============================================================================
fig1 = plt.figure(figsize=(12.6, 6.45), dpi=300, facecolor="white")
gs_main = gridspec.GridSpec(
    1, 2, figure=fig1,
    width_ratios=[1.30, 1.0],
    left=0.232, right=0.955, top=0.835, bottom=0.095,
    wspace=0.22
)

# --- Columna Izquierda: Barras horizontales por categoría y producto ---
ax1 = fig1.add_subplot(gs_main[0])
y_positions = []
y_labels = []
cat_bounds = {}
curr_y = 0.0
for cat in cat_order:
    sub = prod_stats[prod_stats["categoria"] == cat]
    start_y = curr_y
    for _, row in sub.iterrows():
        y_positions.append(curr_y)
        y_labels.append((clean_prod_name(row["nombre"]), cat, int(row["total_ventas"])))
        curr_y += 1.0
    end_y = curr_y - 1.0
    cat_bounds[cat] = (start_y, end_y)
    curr_y += 0.52

for idx_c, cat in enumerate(cat_order):
    y0, y1 = cat_bounds[cat]
    if idx_c % 2 == 0:
        ax1.axhspan(y0 - 0.44, y1 + 0.44, color="#F8FAFC", zorder=0)
    if idx_c < len(cat_order) - 1:
        ax1.axhline(y1 + 0.70, color="#E2E8F0", lw=0.8, zorder=1)
    ymid = (y0 + y1) / 2.0
    c_col = CAT_BAR_COLORS[cat]
    ax1.plot(
        [-0.290, -0.290], [y0 - 0.34, y1 + 0.34],
        transform=ax1.get_yaxis_transform(),
        color=c_col, lw=3.0, solid_capstyle="butt", clip_on=False
    )
    ax1.text(
        -0.308, ymid,
        f"{cat.upper()} ({fmt_dec(cat_pct_map[cat], 1)} %)",
        transform=ax1.get_yaxis_transform(),
        va="center", ha="right", fontsize=7.4, fontweight="bold", color=BLACK, clip_on=False
    )

ax1.barh(
    y_positions,
    [lbl[2] for lbl in y_labels],
    height=0.62,
    color=[CAT_BAR_COLORS[lbl[1]] for lbl in y_labels],
    zorder=3,
)

ax1.set_xlim(0, 245_000)
ax1.set_yticks(y_positions)
ax1.set_yticklabels([lbl[0] for lbl in y_labels], fontsize=8.2, color=BLACK, fontweight="semibold")
ax1.tick_params(axis="y", length=0, pad=6)
ax1.invert_yaxis()
ax1.set_xticks([0, 50_000, 100_000, 150_000, 200_000])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: "0" if x == 0 else f"{int(x/1000)}k"))
ax1.tick_params(axis="x", labelsize=7.9, colors=BLACK)
ax1.grid(axis="x", linestyle=":", alpha=0.8, color=GRID_GRAY, zorder=1)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_xlabel("Unidades vendidas en 30 días (Abril)", fontsize=8.2, fontweight="semibold", color=BLACK, labelpad=4)

for y_p, lbl in zip(y_positions, y_labels):
    _, _, tot = lbl
    ax1.text(
        tot + 3_000, y_p, f"{fmt_int(tot)} u",
        va="center", ha="left", fontsize=7.9, fontweight="bold", color=BLACK, zorder=4
    )

ax1.set_title(
    f"Volumen por Categoría y Producto  |  Total: {fmt_int(total_abr)} u  •  Top 2 Cat.: {fmt_dec(top2_cat_pct, 1)} %",
    fontsize=8.9, fontweight="bold", color=BLACK, loc="left", pad=8
)

# --- Columna Derecha: Arriba Pareto (4 grupos) + Abajo 2 Impulsores ---
gs_right = gs_main[1].subgridspec(2, 1, height_ratios=[1.28, 1.0], hspace=0.48)

# Subpanel Derecho Superior: Pareto 80/20 simplificado (4 columnas)
ax_par = fig1.add_subplot(gs_right[0])
px = np.arange(len(pareto_4_labels))
p_colors = [NAVY, NAVY, NAVY, GRAY_BAR]

ax_par.axvspan(-0.46, 2.46, color="#F4F6F9", zorder=0)
ax_par.axvline(2.46, color="#555555", linestyle=":", lw=1.1, zorder=2)

bars_p = ax_par.bar(px, pareto_4_vals, width=0.52, color=p_colors, zorder=3)
ax_par.set_ylim(0, 238_000)
ax_par.set_xticks(px)
ax_par.set_xticklabels(pareto_4_labels, fontsize=7.7, fontweight="semibold", color=BLACK)
ax_par.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: "0" if v == 0 else f"{int(v/1000)}k"))
ax_par.tick_params(axis="y", labelsize=7.5, colors=BLACK)
ax_par.grid(axis="y", linestyle=":", alpha=0.8, color=GRID_GRAY, zorder=1)
ax_par.spines["top"].set_visible(False)
ax_par.set_ylabel("Unidades", fontsize=7.8, fontweight="semibold", color=BLACK)

for i, (b, val) in enumerate(zip(bars_p, pareto_4_vals)):
    ax_par.text(
        b.get_x() + b.get_width() / 2.0, val + 4_000,
        f"{fmt_k(val)}", ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color=BLACK, zorder=5
    )

ax_par_r = ax_par.twinx()
ax_par_r.set_ylim(0, 112)
ax_par_r.spines["top"].set_visible(False)
ax_par_r.spines["left"].set_visible(False)
ax_par_r.spines["right"].set_color("#999999")
ax_par_r.set_yticks([0, 25, 50, 80, 100])
ax_par_r.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: f"{int(v)} %"))
ax_par_r.tick_params(axis="y", labelsize=7.4, colors=BLACK)

ax_par_r.axhline(80, color="#444444", linestyle="--", lw=1.0, zorder=2)
ax_par_r.text(3.42, 82.5, "80 %", ha="right", va="bottom", fontsize=7.2, fontweight="bold", color=BLACK)

ax_par_r.plot(
    px, pareto_4_cum, color=STEEL, lw=2.2,
    marker="o", ms=5.5, markerfacecolor=STEEL, markeredgecolor="white", markeredgewidth=0.9,
    zorder=6
)

par_offsets = [(0, -13), (0, -13), (0, 9), (0, 8)]
for xi, cv, (dx, dy) in zip(px, pareto_4_cum, par_offsets):
    va = "bottom" if dy > 0 else "top"
    bbox_kw = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.94) if xi == 0 else None
    ax_par_r.annotate(
        f"{fmt_dec(cv, 1)} %", (xi, cv), xytext=(dx, dy), textcoords="offset points",
        ha="center", va=va, fontsize=7.4, fontweight="bold", color=BLACK, bbox=bbox_kw, zorder=7
    )

ax_par.set_title(
    f"Principio de Pareto (80/20): Top 3 = {fmt_dec(top3_pct, 1)} % del volumen",
    fontsize=8.8, fontweight="bold", color=BLACK, loc="left", pad=8
)

# Subpanel Derecho Inferior: 2 Impulsores lado a lado
gs_imp = gs_right[1].subgridspec(1, 2, wspace=0.34)

# Impulsor 1: Efecto Feriados (30 días de Abril)
ax1_hol = fig1.add_subplot(gs_imp[0])
hol_vals = [float(hol_abr[0]), float(hol_abr[1])]
bars_h = ax1_hol.bar([0, 1], hol_vals, width=0.52, color=[SLATE, NAVY], zorder=3)
ax1_hol.set_ylim(0, 2750)
ax1_hol.set_xticks([0, 1])
ax1_hol.set_xticklabels(["Regular", "Feriado"], fontsize=7.9, fontweight="semibold", color=BLACK)
ax1_hol.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: fmt_int(v)))
ax1_hol.tick_params(axis="y", labelsize=7.3, colors=BLACK)
ax1_hol.grid(axis="y", linestyle=":", alpha=0.8, color=GRID_GRAY, zorder=1)
ax1_hol.spines["top"].set_visible(False)
ax1_hol.spines["right"].set_visible(False)
ax1_hol.set_ylabel("u/día prom.", fontsize=7.6, fontweight="semibold", color=BLACK)
for b, val in zip(bars_h, hol_vals):
    ax1_hol.text(
        b.get_x() + b.get_width() / 2.0, val + 60,
        f"{fmt_int(val)}", ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=BLACK
    )
ax1_hol.annotate(
    f"+{fmt_dec(hol_lift_pct, 0)} % ({fmt_dec(hol_ratio, 1)}x)",
    xy=(1, hol_vals[1] * 0.68), xytext=(-0.38, 2240),
    fontsize=7.5, fontweight="bold", color=BLACK,
    bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#777777", lw=0.8),
    arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.0, connectionstyle="arc3,rad=-0.15")
)
ax1_hol.set_title("Efecto Feriados (30 d)", fontsize=8.5, fontweight="bold", color=BLACK, loc="left", pad=7)

# Impulsor 2: Efecto Descuento 20 %
ax1_dsc = fig1.add_subplot(gs_imp[1])
dsc_vals = [base_p38, promo_p38]
bars_d = ax1_dsc.bar([0, 1], dsc_vals, width=0.52, color=[STEEL_MUTED, TEAL], zorder=3)
ax1_dsc.set_ylim(0, 365)
ax1_dsc.set_xticks([0, 1])
ax1_dsc.set_xticklabels(["Precio base", "20 % dto."], fontsize=7.9, fontweight="semibold", color=BLACK)
ax1_dsc.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: fmt_int(v)))
ax1_dsc.tick_params(axis="y", labelsize=7.3, colors=BLACK)
ax1_dsc.grid(axis="y", linestyle=":", alpha=0.8, color=GRID_GRAY, zorder=1)
ax1_dsc.spines["top"].set_visible(False)
ax1_dsc.spines["right"].set_visible(False)
ax1_dsc.set_ylabel("u/día est.", fontsize=7.6, fontweight="semibold", color=BLACK)
for b, val in zip(bars_d, dsc_vals):
    ax1_dsc.text(
        b.get_x() + b.get_width() / 2.0, val + 7,
        f"{fmt_dec(val, 1)}", ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", color=BLACK
    )
ax1_dsc.annotate(
    f"+{fmt_dec(elasticidad_pct, 0)} % dem.",
    xy=(1, promo_p38 * 0.68), xytext=(-0.38, 295),
    fontsize=7.5, fontweight="bold", color=BLACK,
    bbox=dict(boxstyle="square,pad=0.22", facecolor="#FFFFFF", edgecolor="#777777", lw=0.8),
    arrowprops=dict(arrowstyle="->", color=BLACK, lw=1.0, connectionstyle="arc3,rad=-0.15")
)
ax1_dsc.set_title("Efecto Descuento 20 %", fontsize=8.5, fontweight="bold", color=BLACK, loc="left", pad=7)

fig1.text(
    0.022, 0.948,
    "FIGURA 1. PANORAMA COMERCIAL (30 DÍAS): VENTAS POR CATEGORÍA, PARETO 80/20 E IMPULSORES",
    fontsize=10.3, fontweight="bold", color=BLACK
)
fig1.text(
    0.022, 0.912,
    f"Mes analizado: Abril ({fmt_int(total_abr)} unidades)  •  Top 2 categorías: {fmt_dec(top2_cat_pct, 1)} %  •  Top 3 productos (30 % catálogo): {fmt_dec(top3_pct, 1)} % del volumen",
    fontsize=8.1, color=DARK_SUB
)
fig1.savefig(OUT_FIG1, dpi=300, facecolor="white")
plt.close(fig1)

# ==============================================================================
# 6. FIGURA 2: VALIDACIÓN SEMANA A SEMANA (ABRIL) Y PROYECCIÓN (MAYO)
# ==============================================================================
week_labels = [
    "S1\n01–07 Abr",
    "S2\n08–14 Abr",
    "S3\n15–21 Abr",
    "S4\n22–28 Abr",
    "S5\n29 Abr–05 May",
    "S6\n06–12 May",
    "S7\n13–19 May",
    "S8\n20–26 May",
]

x_hist = np.arange(4)
x_proj_line = np.arange(3, 8)
x_proj_pts = np.arange(4, 8)

fig2 = plt.figure(figsize=(12.6, 7.80), dpi=300, facecolor="white")
gs2 = gridspec.GridSpec(
    2, 1, figure=fig2,
    height_ratios=[1.42, 1.0],
    left=0.068, right=0.982, top=0.810, bottom=0.092,
    hspace=0.25
)

ax2_top = fig2.add_subplot(gs2[0])
ax2_bot = fig2.add_subplot(gs2[1], sharex=ax2_top)

for ax in (ax2_top, ax2_bot):
    ax.axvspan(-0.42, 3.5, color="#F8FAFC", zorder=0)
    ax.axvspan(3.5, 7.42, color="#EFF6FF", zorder=0)
    ax.axvline(3.5, color=TEAL, linestyle="--", linewidth=1.3, zorder=2)
    ax.set_xlim(-0.42, 7.42)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.8, color=GRID_GRAY, zorder=1)

# --- Panel Superior: Demanda Total Semanal (10 Productos) ---
real_tot = tot_hist["real"].values
pred_tot = tot_hist["pred"].values
proj_tot_vals = tot_proj["pred"].values
proj_tot_line = np.concatenate([[pred_tot[-1]], proj_tot_vals])
band_tot = proj_tot_line * (mape_abr_tot / 100.0)

ax2_top.plot(x_hist, real_tot, color=NAVY, lw=2.5, marker="o", ms=6.0, label="Venta Real (Histórico)", zorder=4)
ax2_top.plot(x_hist, pred_tot, color=STEEL, lw=2.1, linestyle="--", marker="s", ms=5.2, label="Estimación del Modelo (Ajuste)", zorder=5)
ax2_top.fill_between(
    x_proj_line, proj_tot_line - band_tot, proj_tot_line + band_tot,
    color=TEAL, alpha=0.13, label=f"Margen esperado (±{fmt_dec(mape_abr_tot, 1)} %)", zorder=2
)
ax2_top.plot(x_proj_line, proj_tot_line, color=TEAL, lw=2.5, linestyle="-.", marker="D", ms=5.8, label="Proyección Siguiente Período", zorder=5)

ax2_top.set_ylim(50_000, 152_000)
ax2_top.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: f"{int(v/1000)}k"))
ax2_top.tick_params(axis="y", labelsize=8.0, colors=BLACK)
ax2_top.tick_params(axis="x", labelbottom=False, length=0)
ax2_top.set_ylabel("Unidades semanales", fontsize=8.3, fontweight="semibold", color=BLACK)

ax2_top.text(
    1.5, 143_000,
    f"ABRIL — Período Analizado (Error prom.: {fmt_dec(mape_abr_tot, 1)} % | Precisión: {fmt_dec(prec_abr_tot, 1)} %)",
    ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLACK,
    bbox=dict(boxstyle="square,pad=0.26", facecolor="#FFFFFF", edgecolor="#999999", lw=0.8)
)
ax2_top.text(
    5.5, 143_000,
    f"MAYO — Proyección Siguiente Período ({fmt_int(proj_total_may)} u)",
    ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLACK,
    bbox=dict(boxstyle="square,pad=0.26", facecolor="#FFFFFF", edgecolor="#999999", lw=0.8)
)
ax2_top.text(
    3.54, 56_000, "Cierre Abril (30 días)",
    ha="left", va="center", fontsize=7.6, fontweight="bold", color=BLACK,
    bbox=dict(boxstyle="square,pad=0.18", facecolor="#EFF6FF", edgecolor="none", alpha=0.9)
)

top_offsets_hist = [10, 10, 10, -14]
for xi, rv, dy in zip(x_hist, real_tot, top_offsets_hist):
    va = "bottom" if dy > 0 else "top"
    ax2_top.annotate(
        fmt_k(rv), (xi, rv), xytext=(0, dy), textcoords="offset points",
        ha="center", va=va, fontsize=7.9, fontweight="bold", color=BLACK
    )

top_offsets_proj = [10, -15, 10, -14]
for xi, pv, dy in zip(x_proj_pts, proj_tot_vals, top_offsets_proj):
    va = "bottom" if dy > 0 else "top"
    ax2_top.annotate(
        fmt_k(pv), (xi, pv), xytext=(0, dy), textcoords="offset points",
        ha="center", va=va, fontsize=7.9, fontweight="bold", color=BLACK
    )

ax2_top.legend(
    loc="upper left", bbox_to_anchor=(0.0, 1.098), ncol=4,
    fontsize=7.9, frameon=False, handlelength=2.3, columnspacing=1.5, labelcolor=BLACK
)
ax2_top.set_title(
    f"Demanda Total del Catálogo (10 Productos)  •  Ajuste Semanal en Abril (Cierre S4: {fmt_dec(err_s4_tot, 1)} % error) y Proyección de Mayo",
    fontsize=8.9, fontweight="bold", color=BLACK, loc="left", pad=27
)

# --- Panel Inferior: Producto Líder (Cable HDMI 4K) ---
real_p4 = p4_hist["real"].values
pred_p4 = p4_hist["pred"].values
proj_p4_vals = p4_proj["pred"].values
proj_p4_line = np.concatenate([[pred_p4[-1]], proj_p4_vals])
band_p4 = proj_p4_line * (mape_abr_p4 / 100.0)

ax2_bot.plot(x_hist, real_p4, color=NAVY, lw=2.3, marker="o", ms=5.5, zorder=4)
ax2_bot.plot(x_hist, pred_p4, color=STEEL, lw=2.0, linestyle="--", marker="s", ms=4.8, zorder=5)
ax2_bot.fill_between(x_proj_line, proj_p4_line - band_p4, proj_p4_line + band_p4, color=TEAL, alpha=0.13, zorder=2)
ax2_bot.plot(x_proj_line, proj_p4_line, color=TEAL, lw=2.3, linestyle="-.", marker="D", ms=5.3, zorder=5)

ax2_bot.set_ylim(10_000, 86_000)
ax2_bot.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, pos: f"{int(v/1000)}k"))
ax2_bot.tick_params(axis="y", labelsize=8.0, colors=BLACK)
ax2_bot.set_xticks(np.arange(8))
ax2_bot.set_xticklabels(week_labels, fontsize=7.9, fontweight="semibold", color=BLACK)
ax2_bot.set_ylabel("Unidades semanales", fontsize=8.3, fontweight="semibold", color=BLACK)

bot_offsets_hist = [10, 14, 10, -14]
for xi, rv, dy in zip(x_hist, real_p4, bot_offsets_hist):
    va = "bottom" if dy > 0 else "top"
    ax2_bot.annotate(
        fmt_k(rv), (xi, rv), xytext=(0, dy), textcoords="offset points",
        ha="center", va=va, fontsize=7.7, fontweight="bold", color=BLACK
    )

bot_offsets_proj = [10, -14, 10, -14]
for xi, pv, dy in zip(x_proj_pts, proj_p4_vals, bot_offsets_proj):
    va = "bottom" if dy > 0 else "top"
    ax2_bot.annotate(
        fmt_k(pv), (xi, pv), xytext=(0, dy), textcoords="offset points",
        ha="center", va=va, fontsize=7.7, fontweight="bold", color=BLACK
    )

ax2_bot.set_title(
    f"Producto Líder: Cable HDMI 4K ({fmt_dec(pct_p4_abr, 1)} % de Abril)  •  Precisión semanal: {fmt_dec(prec_abr_p4, 1)} %  |  Proyección Mayo: {fmt_int(proj_p4_may)} u",
    fontsize=8.9, fontweight="bold", color=BLACK, loc="left", pad=8
)

fig2.text(
    0.022, 0.953,
    "FIGURA 2. VALIDACIÓN SEMANA A SEMANA (REAL VS. ESTIMADO) Y PROYECCIÓN DEL SIGUIENTE PERÍODO",
    fontsize=10.3, fontweight="bold", color=BLACK
)
fig2.text(
    0.022, 0.922,
    "Ajuste semanal sobre los 30 días analizados (Abril S1–S4) y proyección operativa de las próximas 4 semanas (Mayo S5–S8)",
    fontsize=8.1, color=DARK_SUB
)
fig2.savefig(OUT_FIG2, dpi=300, facecolor="white")
plt.close(fig2)

print("Figuras generadas:", OUT_FIG1, OUT_FIG2)

# ==============================================================================
# 7. HTML DE 1 PÁGINA A4 (SIN TEXTOS INICIALES, TÍTULOS Y TEXTOS EN NEGRO)
# ==============================================================================
html_content = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Informe Ejecutivo — Análisis de Ventas y Proyección de Demanda</title>
<style>
  @page {
    size: A4 portrait;
    margin: 0;
  }
  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }
  html, body {
    width: 210mm;
    height: 297mm;
    overflow: hidden;
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    background: #FFFFFF;
    color: #000000;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  .page {
    width: 210mm;
    height: 297mm;
    padding: 8mm 10mm 7mm 10mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 5mm;
  }
  .header {
    border-bottom: 2.5px solid #000000;
    padding-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-shrink: 0;
  }
  .header h1 {
    font-size: 13pt;
    font-weight: 800;
    color: #000000;
    line-height: 1.15;
    letter-spacing: -0.1px;
  }
  .header .sub {
    font-size: 8.5pt;
    color: #222222;
    margin-top: 2px;
    font-weight: 500;
  }
  .header-meta {
    text-align: right;
    font-size: 7.6pt;
    color: #000000;
    line-height: 1.3;
    white-space: nowrap;
  }
  .header-meta strong {
    color: #000000;
    display: block;
    font-size: 8pt;
  }
  .figures-wrap {
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 4.5mm;
    min-height: 0;
  }
  .fig-box {
    border: 1px solid #CBD5E1;
    padding: 4px 5px;
    background: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    display: block;
  }
  .footer {
    display: flex;
    justify-content: space-between;
    font-size: 7.3pt;
    color: #000000;
    border-top: 1px solid #000000;
    padding-top: 4px;
    flex-shrink: 0;
  }
</style>
</head>
<body>
<div class="page">

  <div class="header">
    <div>
      <h1>INFORME EJECUTIVO: ANÁLISIS DE VENTAS Y PROYECCIÓN DE DEMANDA</h1>
      <div class="sub">Panorama Comercial (30 Días), Principio de Pareto 80/20 y Proyección Semanal del Siguiente Período</div>
    </div>
    <div class="header-meta">
      <strong>Período analizado: Abril (30 días)</strong>
      Proyección: Mayo (4 semanas) • 10 Productos
    </div>
  </div>

  <div class="figures-wrap">
    <div class="fig-box">
      <img src="artefactos_mlflow/fig1_ejecutivo_ventas_categorias.png" alt="Figura 1 Panorama Comercial 30 días y Pareto 80/20">
    </div>
    <div class="fig-box">
      <img src="artefactos_mlflow/fig2_ejecutivo_solucion_modelo.png" alt="Figura 2 Validación Semanal Real vs Estimado y Proyección">
    </div>
  </div>

  <div class="footer">
    <span>Informe Ejecutivo de Gestión Comercial y Abastecimiento</span>
    <span>Análisis de 30 días (Abril) y Proyección Semanal (Mayo)</span>
  </div>

</div>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print("HTML ejecutivo generado:", OUT_HTML)
