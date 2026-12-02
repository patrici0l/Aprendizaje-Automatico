"""Generador de carpetas individuales por empresa e Informe Consolidado de Feedback (Actividad 3.6 y 3.7).

Crea una carpeta independiente por cada empresa entrevistada (`EMP-01` a `EMP-05`) con su
ficha llena (JSON, Markdown, HTML y PDF de 1 página), su `README.md` y subcarpeta `datos_muestra/`.
Además genera las figuras analíticas consolidadas y compila el `Informe_Consolidado_Feedback_Empresas.pdf`
de 8 páginas A4 (3 páginas ejecutivas + 5 anexos individuales).
"""

import csv
import html
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
FB_DIR = BASE_DIR / "feedback_empresas"
EMP_ROOT = FB_DIR / "empresas"
ART_DIR = BASE_DIR / "artefactos"
REP_DIR = BASE_DIR / "reportes"
EDGE_PATH = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

EMP_ROOT.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#484848"
STEEL = "#7c7c7c"
TEAL = "#6b6b6b"
AMBER = "#878787"
SLATE = "#727272"
DARK = "#282828"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

ESTUDIANTES = (
    "PM Angel Patricio Lucero Loja, Joel Fernando Mejia Quizhpi, "
    "Elian David Villa Hernandez, Erick Andres Salinas Otavalo"
)

CRITERIOS = [
    ("2.1 Claridad visual del reporte", "Claridad visual del reporte (sin jerga técnica)"),
    ("2.2 Relevancia del problema", "Relevancia del problema (quiebres y sobrestock)"),
    ("2.3 Utilidad del pronóstico", "Utilidad del pronóstico semanal y simulación de descuentos"),
    ("2.4 Confianza y comprensión", "Confianza y comprensión de los resultados del modelo"),
    ("2.5 Interés en piloto", "Interés en piloto con datos históricos reales"),
]

LIKERT_TEXT = {1: "Muy bajo", 2: "Bajo", 3: "Neutral", 4: "Alto", 5: "Muy alto"}

EMPRESAS = [
    {
        "codigo": "EMP-01",
        "carpeta": "EMP-01_Comercial_Elian_David",
        "fecha": "01/12/2026",
        "modalidad": "Presencial",
        "empresa": "Comercial Elian David",
        "giro": "Papelería",
        "sector_grupo": "Papelerías",
        "entrevistado": "Luz",
        "cargo": "Vendedora",
        "telefono": "0961441043",
        "correo": "No proporcionado",
        "ciudad": "Chordeleg",
        "ciudad_base": "Chordeleg",
        "sucursales": 1,
        "skus": 1200,
        "skus_txt": "Aprox. 1.200",
        "likert": [5, 5, 4, 4, 5],
        "planificacion": ["Reportes de POS / ERP"],
        "dolor": [
            "Quiebre de stock (agotados)",
            "Sobrestock / capital detenido",
            "Picos en feriados o promociones",
        ],
        "registro_historial": ["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP"],
        "sistema": "ERP/POS",
        "variables_clave": (
            "Inicio de clases, listas escolares, quincenas, feriados, promociones, "
            "precio y disponibilidad de los proveedores."
        ),
        "mas_valorado": (
            "El pronóstico por producto y la alerta de posibles faltantes fueron lo más útil. "
            "El gráfico por semanas permite anticipar la temporada escolar y comprar con más seguridad."
        ),
        "mejoras_sugeridas": (
            "El modelo debe ser sencillo, separar productos escolares de oficina y permitir "
            "corregir pedidos cuando cambien las listas de útiles o los precios del proveedor."
        ),
        "disposicion_piloto": "Sí, comparte muestra",
        "proximo_paso": "Revisar y anonimizar ventas de los últimos 12 meses; enviar muestra en una semana.",
    },
    {
        "codigo": "EMP-02",
        "carpeta": "EMP-02_CopyPapel",
        "fecha": "01/12/2026",
        "modalidad": "Presencial",
        "empresa": "CopyPapel",
        "giro": "Papelería, copias e impresión",
        "sector_grupo": "Papelerías",
        "entrevistado": "Mario Otavalo",
        "cargo": "Encargado",
        "telefono": "0960630184",
        "correo": "No proporcionado",
        "ciudad": "Chordeleg",
        "ciudad_base": "Chordeleg",
        "sucursales": 1,
        "skus": 1800,
        "skus_txt": "Aprox. 1.800",
        "likert": [5, 5, 5, 4, 5],
        "planificacion": ["Reportes de POS / ERP"],
        "dolor": [
            "Quiebre de stock (agotados)",
            "Sobrestock / capital detenido",
            "Picos en feriados o promociones",
        ],
        "registro_historial": ["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP"],
        "sistema": "ERP/POS",
        "variables_clave": (
            "Temporada escolar, trabajos de instituciones, quincena, feriados, promociones, "
            "volumen de copias y disponibilidad de insumos."
        ),
        "mas_valorado": (
            "La simulación de descuentos y la comparación entre demanda esperada y existencias "
            "ayudan a decidir cuánto comprar sin inmovilizar dinero."
        ),
        "mejoras_sugeridas": (
            "Conviene incluir papel, tinta y tóner como insumos críticos, además de una vista diaria "
            "para semanas de matrículas y entregas de proyectos."
        ),
        "disposicion_piloto": "Sí, comparte muestra",
        "proximo_paso": "Exportar tres meses de ventas del POS y validar nombres/códigos de productos antes del piloto.",
    },
    {
        "codigo": "EMP-03",
        "carpeta": "EMP-03_Bizancio_Sucursal_Ricaurte",
        "fecha": "01/12/2026",
        "modalidad": "Presencial",
        "empresa": "Bizancio - Sucursal Ricaurte",
        "giro": "Mueblería y tecnología",
        "sector_grupo": "Mueblería y Tecnología",
        "entrevistado": "Bryam Arias",
        "cargo": "Administrador",
        "telefono": "0989347144",
        "correo": "No proporcionado",
        "ciudad": "Cuenca - Ricaurte",
        "ciudad_base": "Cuenca",
        "sucursales": 2,
        "skus": 900,
        "skus_txt": "Aprox. 900",
        "likert": [4, 5, 5, 4, 5],
        "planificacion": ["Reportes de POS / ERP"],
        "dolor": [
            "Quiebre de stock (agotados)",
            "Sobrestock / capital detenido",
            "Picos en feriados o promociones",
        ],
        "registro_historial": ["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP"],
        "sistema": "ERP/POS",
        "variables_clave": (
            "Quincenas, feriados, promociones a crédito, precio, temporada, campañas en redes, "
            "disponibilidad del proveedor y tiempo de entrega."
        ),
        "mas_valorado": (
            "La clasificación de productos por rotación y el pronóstico por sucursal permiten evitar "
            "exceso de muebles costosos y mantener disponibles los equipos más solicitados."
        ),
        "mejoras_sugeridas": (
            "Separar ventas al contado y a crédito; considerar entregas pendientes, inventario en bodega "
            "y traslados entre las dos sucursales."
        ),
        "disposicion_piloto": "Tal vez (requiere aprobación)",
        "proximo_paso": "Solicitar autorización y preparar una muestra anonimizada por producto, fecha, sucursal y forma de pago.",
    },
    {
        "codigo": "EMP-04",
        "carpeta": "EMP-04_Bizancio_Sucursal_San_Blas",
        "fecha": "01/12/2026",
        "modalidad": "Presencial",
        "empresa": "Bizancio - Sucursal San Blas",
        "giro": "Mueblería",
        "sector_grupo": "Mueblería y Tecnología",
        "entrevistado": "Marlene",
        "cargo": "Vendedora",
        "telefono": "0991929417",
        "correo": "No proporcionado",
        "ciudad": "San Blas - Cuenca",
        "ciudad_base": "Cuenca",
        "sucursales": 1,
        "skus": 550,
        "skus_txt": "Aprox. 550",
        "likert": [5, 5, 4, 4, 5],
        "planificacion": ["Reportes de POS / ERP"],
        "dolor": [
            "Quiebre de stock (agotados)",
            "Sobrestock / capital detenido",
            "Picos en feriados o promociones",
        ],
        "registro_historial": ["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP"],
        "sistema": "ERP/POS",
        "variables_clave": (
            "Quincenas, Día de la Madre, Navidad, promociones, ventas a crédito, precio, "
            "modelos exhibidos y tiempos de reposición."
        ),
        "mas_valorado": (
            "Los gráficos de rotación y la alerta de sobrestock facilitan recomendar compras y promociones "
            "para muebles que permanecen mucho tiempo en exhibición."
        ),
        "mejoras_sugeridas": (
            "Mostrar resultados por familia de muebles, incorporar ventas por cuotas y permitir registrar "
            "pedidos del cliente aunque el producto no esté disponible."
        ),
        "disposicion_piloto": "Tal vez (requiere aprobación)",
        "proximo_paso": "Coordinar con administración el acceso a datos y definir un catálogo único para las sucursales.",
    },
]

VISITAS_NO_CONCRETADAS = [
    {
        "empresa": "JCEV CORP",
        "ciudad": "Cuenca",
        "estado": "Sin respuesta / No recibidos",
        "detalle": (
            "Nunca dieron respuesta para coordinar la visita; al acudir al local no se encontraba "
            "ninguna persona disponible y no recibieron al equipo, por lo que no se obtuvo ningún dato "
            "ni retroalimentación de esta empresa."
        ),
    }
]


def fmt_dec(val: float, dec: int = 2) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def generar_ficha_markdown(emp: dict) -> str:
    marks = lambda opts, selected: " ".join(f"[{'X' if o in selected else ' '}] {o}" for o in opts)
    likert_rows = []
    for idx, (_, label) in enumerate(CRITERIOS):
        v = emp["likert"][idx]
        cols = " | ".join("[X]" if n == v else "[ ]" for n in range(1, 6))
        likert_rows.append(f"| **{label}** | {cols} | {LIKERT_TEXT[v]} ({v}/5) |")

    return f"""# Notas de la visita — {emp['codigo']} ({emp['empresa']})

**Fecha:** {emp['fecha']} | **Modalidad:** {emp['modalidad']} | **Ciudad:** {emp['ciudad']}  
**Equipo entrevistador (UPS):** {ESTUDIANTES}

---

## 1. El local y la persona que nos atendió

| Campo | Detalle |
| :--- | :--- |
| **Empresa / Local** | {emp['empresa']} |
| **Giro / Sector retail** | {emp['giro']} |
| **Ciudad / Ubicación** | {emp['ciudad']} |
| **Sucursales / SKUs aprox.** | {emp['sucursales']} sucursal(es) · {emp['skus_txt']} SKUs |
| **Entrevistado/a** | {emp['entrevistado']} ({emp['cargo']}) |
| **Teléfono / WhatsApp** | {emp['telefono']} |
| **Correo electrónico** | {emp['correo']} |

---

## 2. Evaluación del Reporte Ejecutivo y Propuesta (Escala 1–5)

| Criterio | 1 | 2 | 3 | 4 | 5 | Valor |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
{chr(10).join(likert_rows)}

**Promedio empresa:** **{sum(emp['likert']) / 5:.2f} / 5.00**

---

## 3. Cómo preparan sus pedidos

- **3.1 Planificación actual:** {marks(["Intuición / experiencia", "Excel manual", "Reportes de POS / ERP", "Otro"], emp['planificacion'])}
- **3.2 Principal dolor operativo:** {marks(["Quiebre de stock (agotados)", "Sobrestock / capital detenido", "Caducidad / mermas", "Picos en feriados o promociones"], emp['dolor'])}
- **3.3 Registro de historial:** {marks(["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP", "Parcial / solo facturas", "No registran"], emp['registro_historial'])} · **Sistema:** `{emp['sistema']}`
- **3.4 Variables clave de demanda:** {emp['variables_clave']}

---

## 4. Comentarios del comercio y Acuerdos

- **4.1 Lo más valorado del pitch:** {emp['mas_valorado']}
- **4.2 Mejoras o adaptaciones sugeridas:** {emp['mejoras_sugeridas']}
- **4.3 Disposición para piloto:** {marks(["Sí, comparte muestra", "Tal vez (requiere aprobación)", "No por ahora, solo feedback"], [emp['disposicion_piloto']])}
- **Próximo paso acordado:** {emp['proximo_paso']}

---

## 5. Registro y Validación

- **Estudiante(s) entrevistador(es):** {ESTUDIANTES}
- **Contacto de empresa:** {emp['entrevistado']} — {emp['cargo']}
"""


FICHA_CSS = """
  .ficha-page {
    width: 210mm;
    height: 297mm;
    padding: 8.5mm 11mm 7.5mm 11mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 4.5px;
    overflow: hidden;
    background: #ffffff;
    color: #282828;
  }
  .f-header {
    border-bottom: 2.3px solid #323232;
    padding-bottom: 4px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }
  .f-header h2 {
    font-size: 11.8pt;
    font-weight: 800;
    color: #323232;
    line-height: 1.12;
  }
  .f-header .sub {
    font-size: 7.9pt;
    color: #535353;
    margin-top: 2px;
  }
  .f-meta {
    text-align: right;
    font-size: 7.5pt;
    color: #282828;
    line-height: 1.3;
    white-space: nowrap;
  }
  .f-meta strong { color: #323232; }
  .f-sec {
    border: 1px solid #d3d3d3;
    border-top: 2.2px solid #323232;
    padding: 4.5px 7.5px;
  }
  .f-sec.steel { border-top-color: #767676; }
  .f-sec-title {
    font-size: 8.0pt;
    font-weight: 800;
    color: #323232;
    text-transform: uppercase;
    margin-bottom: 4px;
    display: flex;
    justify-content: space-between;
  }
  .f-sec.steel .f-sec-title { color: #3f3f3f; }
  .f-grid2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px 10px;
    font-size: 7.7pt;
  }
  .f-grid3 {
    display: grid;
    grid-template-columns: 1.3fr 0.75fr 0.95fr;
    gap: 3px 10px;
    font-size: 7.7pt;
    margin-top: 3px;
  }
  .f-kv {
    background: #fafafa;
    border: 1px solid #e7e7e7;
    padding: 2.5px 5.5px;
  }
  .f-kv b { color: #323232; display: block; font-size: 7.0pt; text-transform: uppercase; }
  table.f-likert {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
  }
  table.f-likert th {
    background: #f4f4f4;
    color: #323232;
    padding: 3px 5px;
    border: 1px solid #d3d3d3;
    text-align: center;
  }
  table.f-likert th.left { text-align: left; }
  table.f-likert td {
    padding: 3.2px 5px;
    border: 1px solid #d3d3d3;
  }
  table.f-likert td.c { text-align: center; width: 24px; font-weight: 700; color: #323232; }
  table.f-likert td.v { width: 72px; font-weight: 700; color: #565656; text-align: center; }
  .f-q { font-size: 7.6pt; margin-bottom: 3.5px; line-height: 1.28; }
  .f-q:last-child { margin-bottom: 0; }
  .f-ql { font-weight: 700; color: #323232; }
  .f-ans {
    background: #fafafa;
    border: 1px solid #e7e7e7;
    padding: 3px 6px;
    margin-top: 1.5px;
    font-size: 7.55pt;
    line-height: 1.28;
  }
  .f-sig {
    display: grid;
    grid-template-columns: 1.65fr 0.85fr;
    gap: 10px;
    font-size: 7.4pt;
  }
  .f-footer {
    display: flex;
    justify-content: space-between;
    font-size: 6.8pt;
    color: #727272;
    border-top: 1px solid #d3d3d3;
    padding-top: 2.5px;
  }
"""


def render_ficha_inner_html(emp: dict, anexo_label: str = "Anexo Individual de Retroalimentación Empresarial") -> str:
    e = html.escape
    def marks(opts, sel):
        return ", ".join(e(o) for o in opts if o in sel)

    likert_trs = []
    for idx, (_, label) in enumerate(CRITERIOS):
        v = emp["likert"][idx]
        tds = "".join(f"<td class='c'>{'[X]' if n == v else '[ ]'}</td>" for n in range(1, 6))
        likert_trs.append(
            f"<tr><td>{e(label)}</td>{tds}<td class='v'>{e(LIKERT_TEXT[v])} ({v}/5)</td></tr>"
        )

    return f"""
  <div class="f-header">
    <div>
      <h2>{e(emp['empresa'])}</h2>
      <div class="sub">Notas de la visita · {e(emp['giro'])}</div>
    </div>
    <div class="f-meta">
      <strong>{e(emp['codigo'])}</strong><br>
      Fecha: {e(emp['fecha'])} | Modalidad: [X] {e(emp['modalidad'])}
    </div>
  </div>

  <div class="f-sec">
    <div class="f-sec-title"><span>El local y la persona que nos atendió</span><span>Uso Académico Confidencial</span></div>
    <div class="f-grid2">
      <div class="f-kv"><b>Empresa / Local</b>{e(emp['empresa'])}</div>
      <div class="f-kv"><b>Giro / Sector Retail</b>{e(emp['giro'])}</div>
      <div class="f-kv"><b>Entrevistado/a y Cargo</b>{e(emp['entrevistado'])} — {e(emp['cargo'])}</div>
      <div class="f-kv"><b>Teléfono / WhatsApp &amp; Correo</b>{e(emp['telefono'])} | {e(emp['correo'])}</div>
    </div>
    <div class="f-grid3">
      <div class="f-kv"><b>Ciudad / Ubicación</b>{e(emp['ciudad'])}</div>
      <div class="f-kv"><b>N.º Sucursales</b>{emp['sucursales']}</div>
      <div class="f-kv"><b>Productos distintos (aprox.)</b>{e(emp['skus_txt'])}</div>
    </div>
  </div>

  <div class="f-sec steel">
    <div class="f-sec-title"><span>Cómo valoraron el reporte (1 = muy bajo, 5 = muy alto)</span><span>Prom: {fmt_dec(sum(emp['likert'])/5, 2)}/5</span></div>
    <table class="f-likert">
      <thead><tr><th class="left">Criterio evaluado</th><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th><th>Valor</th></tr></thead>
      <tbody>{"".join(likert_trs)}</tbody>
    </table>
  </div>

  <div class="f-sec">
    <div class="f-sec-title"><span>Cómo preparan sus pedidos</span></div>
    <div class="f-q"><span class="f-ql">¿Cómo deciden qué pedir?</span> {marks(["Intuición / experiencia", "Excel manual", "Reportes de POS / ERP", "Otro"], emp['planificacion'])}</div>
    <div class="f-q"><span class="f-ql">¿Qué se les complica al manejar inventario?</span> {marks(["Quiebre de stock (agotados)", "Sobrestock / capital detenido", "Caducidad / mermas", "Picos en feriados o promociones"], emp['dolor'])}</div>
    <div class="f-q"><span class="f-ql">¿Dónde guardan sus ventas?</span> {marks(["Sí, exportable (CSV / Excel)", "Sí, dentro de POS/ERP", "Parcial / solo facturas", "No registran"], emp['registro_historial'])} &nbsp;|&nbsp; <b>Sistema:</b> {e(emp['sistema'])}</div>
    <div class="f-q"><span class="f-ql">¿Cuándo cambian más sus ventas?</span>
      <div class="f-ans">{e(emp['variables_clave'])}</div>
    </div>
  </div>

  <div class="f-sec steel">
    <div class="f-sec-title"><span>Lo que nos contó el comercio</span></div>
    <div class="f-q"><span class="f-ql">¿Qué parte del reporte les serviría más?</span>
      <div class="f-ans">{e(emp['mas_valorado'])}</div>
    </div>
    <div class="f-q"><span class="f-ql">¿Qué cambiarían para usarlo en su local?</span>
      <div class="f-ans">{e(emp['mejoras_sugeridas'])}</div>
    </div>
    <div class="f-q"><span class="f-ql">¿Podrían compartir una muestra de ventas sin datos personales?</span> {marks(["Sí, comparte muestra", "Tal vez (requiere aprobación)", "No por ahora, solo feedback"], [emp['disposicion_piloto']])}</div>
    <div class="f-q"><span class="f-ql">Próximo paso acordado:</span>
      <div class="f-ans">{e(emp['proximo_paso'])}</div>
    </div>
  </div>

  <div class="f-sec">
    <div class="f-sec-title"><span>Registro de la visita</span></div>
    <div class="f-sig">
      <div class="f-kv"><b>Equipo de Estudiantes (UPS)</b>{e(ESTUDIANTES)}</div>
      <div class="f-kv"><b>Representante de la Empresa</b>{e(emp['entrevistado'])} ({e(emp['cargo'])})</div>
    </div>
  </div>

  <div class="f-footer">
    <span>Universidad Politécnica Salesiana • Aprendizaje Automático — Examen Interciclo</span>
    <span>{e(anexo_label)}</span>
  </div>
"""


def generar_ficha_html_completa(emp: dict) -> str:
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>{html.escape(emp['codigo'])} — {html.escape(emp['empresa'])}</title>
<style>
  @page {{ size: A4 portrait; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 210mm; height: 297mm; overflow: hidden;
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  {FICHA_CSS}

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
<div class="ficha-page">
{render_ficha_inner_html(emp, f"Ficha Individual {emp['codigo']} — Actividad 3.6")}
</div>
</body>
</html>
"""


def generar_readme_empresa(emp: dict) -> str:
    return f"""# {emp['codigo']} — {emp['empresa']}

- **Giro / Sector:** {emp['giro']}
- **Ciudad:** {emp['ciudad']} ({emp['sucursales']} sucursal/es · {emp['skus_txt']} SKUs)
- **Contacto:** {emp['entrevistado']} ({emp['cargo']}) · Tel: `{emp['telefono']}`
- **Fecha / Modalidad:** {emp['fecha']} ({emp['modalidad']})
- **Evaluación promedio:** **{sum(emp['likert']) / 5:.2f} / 5.00**
- **Disposición piloto:** `{emp['disposicion_piloto']}`
- **Próximo paso:** {emp['proximo_paso']}

## Archivos de esta Empresa
- `{emp['codigo']}_Ficha_Feedback.pdf` — Ficha oficial lista para adjuntar/archivar.
- `{emp['codigo']}_Ficha_Feedback.md` y `.html` — Versiones editables.
- `{emp['codigo']}_Datos.json` — Registro estructurado.
- `datos_muestra/` — Carpeta reservada para guardar la muestra histórica CSV/Excel de esta empresa cuando la envíe.
"""


SHORT_LABELS = {
    "EMP-01": "EMP-01 Elian David",
    "EMP-02": "EMP-02 CopyPapel",
    "EMP-03": "EMP-03 Bizancio Ric.",
    "EMP-04": "EMP-04 Bizancio S.B.",
}


def generar_figuras_consolidadas():
    # Figura 1: Promedio Likert por criterio + Mapa de calor 4x5
    matriz = np.array([e["likert"] for e in EMPRESAS], dtype=float)
    prom_crit = matriz.mean(axis=0)
    etq_crit = [c[0] for c in CRITERIOS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.1), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})

    y = np.arange(len(etq_crit))
    cols_bar = [TEAL if v >= 4.75 else NAVY for v in prom_crit]
    bars = ax1.barh(y, prom_crit, color=cols_bar, height=0.56)
    ax1.set_yticks(y)
    ax1.set_yticklabels(etq_crit, fontsize=8.8, fontweight="bold", color=DARK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 5.85)
    ax1.axvline(4.0, color=STEEL, linestyle="--", lw=1.3)
    ax1.text(4.04, 4.42, "Umbral Alto (4,0)", fontsize=7.6, fontweight="bold", color=STEEL, va="bottom")
    for b, val in zip(bars, prom_crit):
        ax1.text(val + 0.08, b.get_y() + b.get_height() / 2, f"{fmt_dec(val, 2)} / 5",
                 va="center", fontsize=8.8, fontweight="bold", color=DARK)
    ax1.set_xlabel("Calificación promedio (escala 1 a 5)", fontsize=9.0)
    ax1.set_title(f"A. Evaluación Promedio por Criterio (Global: {fmt_dec(matriz.mean(), 2)} / 5,00)",
                  fontsize=10.2, fontweight="bold", color=NAVY, loc="left")
    ax1.grid(axis="x", alpha=0.3)

    ax2.imshow(matriz, cmap="Greys", vmin=3.0, vmax=5.2, aspect="auto")
    ax2.set_xticks(np.arange(len(etq_crit)))
    ax2.set_xticklabels(["2.1\nClaridad", "2.2\nRelevancia", "2.3\nUtilidad", "2.4\nConfianza", "2.5\nPiloto"],
                        fontsize=8.3, fontweight="bold", color=DARK)
    ax2.set_yticks(np.arange(len(EMPRESAS)))
    ax2.set_yticklabels([SHORT_LABELS[e["codigo"]] for e in EMPRESAS], fontsize=8.4, fontweight="semibold", color=DARK)
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            val = int(matriz[i, j])
            txt_col = "white" if val >= 5 else DARK
            ax2.text(j, i, f"{val}/5", ha="center", va="center", fontsize=9.2, fontweight="bold", color=txt_col)
    ax2.set_title("B. Matriz de Calificación por Empresa (4 × 5)", fontsize=10.2, fontweight="bold", color=NAVY, loc="left")
    ax2.grid(False)

    plt.tight_layout()
    fig.savefig(ART_DIR / "fig_36_evaluacion_likert_empresas.png", dpi=220)
    plt.close(fig)

    # Figura 2: SKUs por empresa según disposición piloto + Diagnóstico operativo común
    fig2, (ax_sku, ax_diag) = plt.subplots(1, 2, figsize=(12.8, 3.6), dpi=220, gridspec_kw={"width_ratios": [1.2, 1.0]})

    orden_emp = sorted(EMPRESAS, key=lambda x: x["skus"], reverse=True)
    noms = [SHORT_LABELS[e["codigo"]] for e in orden_emp]
    skus = [e["skus"] for e in orden_emp]
    cols_p = [TEAL if e["disposicion_piloto"].startswith("Sí") else AMBER for e in orden_emp]

    y2 = np.arange(len(orden_emp))
    b2 = ax_sku.barh(y2, skus, color=cols_p, height=0.54)
    ax_sku.set_yticks(y2)
    ax_sku.set_yticklabels(noms, fontsize=8.5, fontweight="semibold", color=DARK)
    ax_sku.invert_yaxis()
    ax_sku.set_xlim(0, max(skus) * 1.28)
    for b, v, e_obj in zip(b2, skus, orden_emp):
        st = "Sí (Directo)" if e_obj["disposicion_piloto"].startswith("Sí") else "En aprobación"
        ax_sku.text(v + 35, b.get_y() + b.get_height() / 2, f"{v:,} SKUs ({st})".replace(",", "."),
                    va="center", fontsize=8.1, fontweight="bold", color=DARK)
    ax_sku.set_xlabel("Catálogo estimado (SKUs activos)", fontsize=8.8)
    ax_sku.set_title(f"A. Alcance de Catálogo y Piloto (Total: {sum(skus):,} SKUs)".replace(",", "."),
                     fontsize=9.9, fontweight="bold", color=NAVY, loc="left")
    ax_sku.grid(axis="x", alpha=0.3)

    diag_items = [
        ("Usa POS / ERP hoy", 100),
        ("Exportable CSV/Excel", 100),
        ("Sufre quiebres de stock", 100),
        ("Sufre sobrestock", 100),
        ("Picos en feriados/promos", 100),
        ("Muestra lista inmediata", 50),
    ]
    d_lbls = [d[0] for d in diag_items]
    d_vals = [d[1] for d in diag_items]
    d_cols = [NAVY if v == 100 else TEAL for v in d_vals]
    yd = np.arange(len(diag_items))
    bd = ax_diag.barh(yd, d_vals, color=d_cols, height=0.56)
    ax_diag.set_yticks(yd)
    ax_diag.set_yticklabels(d_lbls, fontsize=8.4, fontweight="semibold", color=DARK)
    ax_diag.invert_yaxis()
    ax_diag.set_xlim(0, 122)
    for b, v in zip(bd, d_vals):
        n_emp = int(round(v / 25))
        ax_diag.text(v + 2, b.get_y() + b.get_height() / 2, f"{v}% ({n_emp}/4)",
                     va="center", fontsize=8.2, fontweight="bold", color=DARK)
    ax_diag.set_xlabel("% de empresas entrevistadas (N = 4)", fontsize=8.8)
    ax_diag.set_title("B. Diagnóstico Operativo y Preparación de Datos",
                      fontsize=9.9, fontweight="bold", color=NAVY, loc="left")
    ax_diag.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig2.savefig(ART_DIR / "fig_36_perfil_y_pilotos_empresas.png", dpi=220)
    plt.close(fig2)


def main():
    # 1. Crear carpetas por empresa y exportar consolidados JSON/CSV
    resumen_rows = []
    for emp in EMPRESAS:
        comp_dir = EMP_ROOT / emp["carpeta"]
        (comp_dir / "datos_muestra").mkdir(parents=True, exist_ok=True)

        emp_full = {**emp, "estudiantes_entrevistadores": ESTUDIANTES, "promedio_likert": round(sum(emp["likert"]) / 5, 2)}
        (comp_dir / f"{emp['codigo']}_Datos.json").write_text(
            json.dumps(emp_full, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (comp_dir / f"{emp['codigo']}_Ficha_Feedback.md").write_text(
            generar_ficha_markdown(emp), encoding="utf-8"
        )
        html_p = comp_dir / f"{emp['codigo']}_Ficha_Feedback.html"
        html_p.write_text(generar_ficha_html_completa(emp), encoding="utf-8")

        (comp_dir / "README.md").write_text(generar_readme_empresa(emp), encoding="utf-8")

        resumen_rows.append({
            "Codigo": emp["codigo"],
            "Empresa": emp["empresa"],
            "Giro": emp["giro"],
            "Ciudad": emp["ciudad"],
            "Contacto": f"{emp['entrevistado']} ({emp['cargo']})",
            "Telefono": emp["telefono"],
            "Sucursales": emp["sucursales"],
            "SKUs_Aprox": emp["skus"],
            "C1_Claridad": emp["likert"][0],
            "C2_Relevancia": emp["likert"][1],
            "C3_Utilidad": emp["likert"][2],
            "C4_Confianza": emp["likert"][3],
            "C5_Piloto": emp["likert"][4],
            "Promedio": round(sum(emp["likert"]) / 5, 2),
            "ERP_POS_Exportable": "Sí",
            "Disposicion_Piloto": emp["disposicion_piloto"],
            "Proximo_Paso": emp["proximo_paso"],
        })

    (FB_DIR / "consolidado_feedback.json").write_text(
        json.dumps({
            "estudiantes": ESTUDIANTES,
            "n_empresas_entrevistadas": len(EMPRESAS),
            "empresas": EMPRESAS,
            "visitas_no_concretadas": VISITAS_NO_CONCRETADAS,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with open(FB_DIR / "consolidado_feedback.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(resumen_rows[0].keys()))
        writer.writeheader()
        writer.writerows(resumen_rows)

    # 2. Generar figuras consolidadas
    generar_figuras_consolidadas()

    # 3. Construir Informe Consolidado de 7 páginas (3 ejecutivas + 4 anexos)
    matriz = np.array([e["likert"] for e in EMPRESAS], dtype=float)
    prom_global = float(matriz.mean())
    total_skus = sum(e["skus"] for e in EMPRESAS)
    total_suc = sum(e["sucursales"] for e in EMPRESAS)

    tabla_empresas_trs = []
    for emp in EMPRESAS:
        prom_e = sum(emp["likert"]) / 5.0
        badge_cls = "badge-si" if emp["disposicion_piloto"].startswith("Sí") else "badge-talvez"
        badge_txt = "Sí (Directo)" if emp["disposicion_piloto"].startswith("Sí") else "Tal vez (Aprob.)"
        tabla_empresas_trs.append(
            f"<tr>"
            f"<td><b>{html.escape(emp['codigo'])}</b></td>"
            f"<td><b>{html.escape(emp['empresa'])}</b><br><span class='muted'>{html.escape(emp['giro'])}</span></td>"
            f"<td>{html.escape(emp['ciudad'])}</td>"
            f"<td>{html.escape(emp['entrevistado'])}<br><span class='muted'>{html.escape(emp['cargo'])} · {html.escape(emp['telefono'])}</span></td>"
            f"<td class='num'>{emp['skus']:,}</td>".replace(",", ".") +
            f"<td class='num'><b>{fmt_dec(prom_e, 2)}</b></td>"
            f"<td><span class='{badge_cls}'>{badge_txt}</span></td>"
            f"<td>{html.escape(emp['proximo_paso'])}</td>"
            f"</tr>"
        )

    anexos_html = []
    for idx, emp in enumerate(EMPRESAS, start=1):
        lbl_anexo = f"Anexo {idx} / 4 — Ficha {emp['codigo']} ({emp['empresa']})"
        anexos_html.append(
            f"<div class='page ficha-page'>\n"
            f"{render_ficha_inner_html(emp, lbl_anexo)}\n"
            f"</div>"
        )

    informe_html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Informe Consolidado de Feedback de Empresas — Examen Interciclo</title>
<style>
  @page {{ size: A4 portrait; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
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
    padding: 9.5mm 11.5mm 8mm 11.5mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    page-break-after: always;
  }}
  .page:last-child {{ page-break-after: auto; }}

  .header {{
    border-bottom: 2.5px solid #484848;
    padding-bottom: 5px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .header h1 {{ font-size: 12.6pt; font-weight: 800; color: #484848; line-height: 1.15; }}
  .header .sub {{ font-size: 8.2pt; color: #535353; margin-top: 2px; }}
  .header-meta {{ text-align: right; font-size: 7.5pt; color: #535353; line-height: 1.3; white-space: nowrap; }}
  .header-meta strong {{ color: #484848; display: block; font-size: 8pt; }}

  .meta-strip {{
    background: #fafafa;
    border: 1px solid #d3d3d3;
    border-left: 4px solid #484848;
    padding: 5.5px 9px;
    font-size: 7.8pt;
    line-height: 1.35;
    display: flex;
    justify-content: space-between;
    gap: 10px;
  }}
  .meta-strip b {{ color: #484848; }}

  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }}
  .kpi-card {{
    background: #fafafa; border: 1px solid #d3d3d3; border-left: 4px solid #484848; padding: 6px 8px;
  }}
  .kpi-card.teal {{ border-left-color: #6b6b6b; }}
  .kpi-card.steel {{ border-left-color: #7c7c7c; }}
  .kpi-val {{ font-size: 13pt; font-weight: 800; color: #484848; line-height: 1.1; }}
  .kpi-card.teal .kpi-val {{ color: #6b6b6b; }}
  .kpi-lbl {{ font-size: 7.1pt; font-weight: 700; color: #535353; text-transform: uppercase; margin-top: 2.5px; }}

  .card {{
    border: 1px solid #d3d3d3;
    border-top: 2.3px solid #484848;
    padding: 6.5px 9px;
    background: #ffffff;
  }}
  .card.teal {{ border-top-color: #6b6b6b; }}
  .card-title {{
    font-size: 8.6pt; font-weight: 800; color: #484848; text-transform: uppercase; margin-bottom: 4px;
  }}
  .card.teal .card-title {{ color: #6b6b6b; }}
  .card p {{ font-size: 8.1pt; line-height: 1.34; color: #282828; }}

  .two-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .three-cols {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }}

  ul.bullets {{ list-style: none; display: flex; flex-direction: column; gap: 3.5px; }}
  ul.bullets li {{ font-size: 7.95pt; line-height: 1.28; padding-left: 10px; position: relative; }}
  ul.bullets li::before {{ content: "•"; position: absolute; left: 0; top: 0; color: #484848; font-weight: 900; }}

  .fig-box {{ border: 1px solid #d3d3d3; padding: 4px 6px; background: #ffffff; }}
  .fig-box img {{ width: 100%; height: auto; display: block; }}
  .fig-caption {{ font-size: 7.6pt; color: #535353; margin-top: 3px; line-height: 1.25; }}

  table.emp-table {{ width: 100%; border-collapse: collapse; font-size: 7.35pt; }}
  table.emp-table th {{
    background: #484848; color: #ffffff; padding: 4.5px 5px; text-align: left; font-weight: 700;
  }}
  table.emp-table td {{ padding: 4.5px 5px; border: 1px solid #d3d3d3; vertical-align: top; line-height: 1.25; }}
  table.emp-table tr:nth-child(even) td {{ background: #fafafa; }}
  table.emp-table td.num {{ text-align: right; white-space: nowrap; }}
  .muted {{ color: #727272; font-size: 6.95pt; }}
  .badge-si {{
    display: inline-block; background: #ececec; color: #6b6b6b; border: 1px solid #bebebe;
    padding: 1.5px 5px; font-weight: 700; font-size: 6.9pt; white-space: nowrap;
  }}
  .badge-talvez {{
    display: inline-block; background: #f1f1f1; color: #535353; border: 1px solid #d0d0d0;
    padding: 1.5px 5px; font-weight: 700; font-size: 6.9pt; white-space: nowrap;
  }}

  .warn-box {{
    background: #fafafa;
    border: 1px solid #e2e2e2;
    border-left: 4px solid #878787;
    padding: 5.5px 9px;
    font-size: 7.75pt;
    line-height: 1.32;
    color: #282828;
  }}
  .warn-box b {{ color: #535353; }}

  .ref-list {{ font-size: 7.45pt; line-height: 1.32; color: #3f3f3f; display: flex; flex-direction: column; gap: 3px; }}
  .footer {{
    display: flex; justify-content: space-between; font-size: 7.0pt; color: #727272;
    border-top: 1px solid #d3d3d3; padding-top: 3.5px;
  }}
  {FICHA_CSS}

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

<!-- ==================== PÁGINA 1: RESUMEN Y EVALUACIÓN ==================== -->
<div class="page">
  <div class="header">
    <div>
      <h1>Qué nos dijeron los comercios sobre el pronóstico de ventas</h1>
      <div class="sub">Entrevistas en Chordeleg y Cuenca y próximos pasos para probar el pronóstico</div>
    </div>
    <div class="header-meta">
      <strong>UPS Ecuador • Computación</strong>
      Aprendizaje Automático • 01/12/2026
    </div>
  </div>

  <div class="meta-strip">
    <div><b>Estudiantes:</b> {html.escape(ESTUDIANTES)}</div>
    <div style="white-space:nowrap;"><b>Docente:</b> Ing. Remigio Hurtado, PhD.</div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card">
      <div class="kpi-val">4 entrevistas</div>
      <div class="kpi-lbl">Dos papelerías y dos sucursales de Bizancio</div>
    </div>
    <div class="kpi-card steel">
      <div class="kpi-val">4.450 SKUs</div>
      <div class="kpi-lbl">Catálogo acumulado (5 sucursales)</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">{fmt_dec(prom_global, 2)} / 5,00</div>
      <div class="kpi-lbl">Valoración media de los cinco criterios</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">100 % (4/4)</div>
      <div class="kpi-lbl">Puntuaron con 5/5 el interés en probarlo</div>
    </div>
  </div>

  <div class="card">
    <div class="card-title">Lo que escuchamos en las visitas</div>
    <p>
      En Chordeleg conversamos con Comercial Elian David y CopyPapel. En Cuenca nos recibieron las sucursales de Bizancio en Ricaurte y San Blas. Los cuatro locales señalaron el mismo problema al preparar un pedido: a veces falta el producto que busca el cliente mientras otros siguen en bodega. Todos mostraron interés en probar el pronóstico. La confianza recibió 4 de 5 puntos en cada entrevista. Quieren ver cómo funciona con sus propias ventas.</p>
  </div>

  <div class="fig-box">
    <img src="../artefactos/fig_36_evaluacion_likert_empresas.png" alt="Evaluación Likert Consolidada">
    <div class="fig-caption">
      <b>Figura 1.</b> Calificación promedio por criterio (Izq.) y matriz individual sobre las 4 empresas entrevistadas (Der.). Destacan <b>Relevancia (5,00)</b>, <b>Interés en piloto (5,00)</b> y <b>Claridad visual (4,75)</b>; la brecha principal está en <b>Confianza (4,00)</b> hasta validar con datos reales de cada local.
    </div>
  </div>

  <div class="two-cols">
    <div class="card">
      <div class="card-title">Cómo valoraron la propuesta</div>
      <ul class="bullets">
        <li><b>Claridad del reporte:</b> 3 de 4 empresas calificaron la claridad visual con 5/5 y 1 con 4/5 (promedio <b>4,75</b>).</li>
        <li><b>Utilidad para el negocio:</b> La simulación de descuentos y alertas de faltantes alcanzaron <b>4,50/5,00</b>.</li>
        <li><b>Brecha de confianza inicial (4,00/5):</b> Las empresas confían en el enfoque, pero esperan verlo validado sobre sus propios SKUs.</li>
      </ul>
    </div>
    <div class="card teal">
      <div class="card-title">Quién puede compartir ventas</div>
      <ul class="bullets">
        <li><b>100 % digitalizado:</b> Las 4 empresas utilizan sistemas <b>ERP/POS</b> capaces de exportar ventas a <b>CSV / Excel</b>.</li>
        <li><b>Dos muestras ofrecidas:</b> <i>Comercial Elian David</i> (12 meses) y <i>CopyPapel</i> (3 meses) confirmaron envío directo.</li>
        <li><b>Dos sucursales pendientes de autorización:</b> <i>Bizancio Ricaurte</i> y <i>Bizancio San Blas</i> coordinarán muestra por sucursal y forma de pago.</li>
      </ul>
    </div>
  </div>

  <div class="footer">
    <span>Universidad Politécnica Salesiana • Informe Consolidado de Feedback (Actividad 3.6)</span>
    <span>Página 1 / 7 — Resumen Ejecutivo y Evaluación Cuantitativa</span>
  </div>
</div>

<!-- ==================== PÁGINA 2: DIAGNÓSTICO Y MATRIZ ==================== -->
<div class="page">
  <div class="header">
    <div>
      <h1>Contactos y acuerdos de seguimiento</h1>
      <div class="sub">Con quién hablamos, qué registros tiene cada local y en qué quedamos</div>
    </div>
    <div class="header-meta">
      <strong>Total catálogo: {total_skus:,} SKUs</strong>
      {total_suc} sucursales en Azuay
    </div>
  </div>

  <div class="fig-box">
    <img src="../artefactos/fig_36_perfil_y_pilotos_empresas.png" alt="Perfil de SKUs y Diagnóstico Operativo">
    <div class="fig-caption">
      <b>Figura 2.</b> (Izq.) Volumen de SKUs por empresa según estado de acceso a datos para piloto; (Der.) Coincidencia del 100 % (4/4) en uso de ERP/POS exportable y en los tres problemas de inventario (quiebre de stock, sobrestock y picos en feriados/promociones).
    </div>
  </div>

  <div class="card">
    <div class="card-title">Acuerdos por local</div>
    <table class="emp-table">
      <thead>
        <tr>
          <th>Código</th>
          <th>Empresa / Giro</th>
          <th>Ciudad</th>
          <th>Contacto / Teléfono</th>
          <th>SKUs</th>
          <th>Prom.</th>
          <th>Piloto</th>
          <th>Compromiso / Próximo Paso</th>
        </tr>
      </thead>
      <tbody>
        {"".join(tabla_empresas_trs)}
      </tbody>
    </table>
  </div>

  <div class="warn-box">
    También intentamos visitar JCEV CORP en Cuenca. La entrevista quedó pendiente. Los promedios y anexos corresponden a las cuatro entrevistas completadas.
  </div>

  <div class="two-cols">
    <div class="card">
      <div class="card-title">Qué cambia las ventas, según los comercios</div>
      <ul class="bullets">
        <li><b>Calendario compartido (4/4):</b> Quincenas, feriados nacionales, inicio de clases/temporada escolar, Día de la Madre y Navidad.</li>
        <li><b>Condiciones comerciales:</b> Ventas al contado vs. crédito/cuotas, promociones, campañas en redes y precios del proveedor.</li>
        <li><b>Operación e insumos:</b> Disponibilidad de proveedores, entregas pendientes, modelos exhibidos y traslados entre sucursales.</li>
      </ul>
    </div>
    <div class="card teal">
      <div class="card-title">Después de las visitas</div>
      <ul class="bullets">
        <li><b>Semana 1 (Primeras muestras):</b> Recibir exportaciones CSV/Excel de <i>Comercial Elian David</i> y <i>CopyPapel</i> y comprobar si el pronóstico anticipa las ventas de sus productos.</li>
        <li><b>Semana 2 (Seguimiento con Bizancio):</b> Seguimiento con administración de <i>Bizancio</i> (Ricaurte y San Blas) para catálogo único, crédito y traslados.</li>
        <li><b>Para cada local:</b> Devolver tablero con alertas de reorden y rotación por categoría a cada empresa participante.</li>
      </ul>
    </div>
  </div>

  <div class="footer">
    <span>Universidad Politécnica Salesiana • Informe Consolidado de Feedback (Actividad 3.6)</span>
    <span>Página 2 / 7 — Diagnóstico Operativo y Directorio Consolidado</span>
  </div>
</div>

<!-- ==================== PÁGINA 3: SÍNTESIS, ADAPTACIÓN Y CONCLUSIONES 3.7 ==================== -->
<div class="page">
  <div class="header">
    <div>
      <h1>Qué hace falta para probarlo en cada local</h1>
      <div class="sub">Las papelerías y las mueblerías necesitan tomar decisiones distintas.</div>
    </div>
    <div class="header-meta">
      <strong>Principio de la Guía</strong>
      El mejor modelo es el que se adapta y entiende
    </div>
  </div>

  <div class="two-cols">
    <div class="card">
      <div class="card-title">1. Sector Papelería y Copias (EMP-01, EMP-02)</div>
      <ul class="bullets">
        <li><b>Lo más valorado:</b> Pronóstico semanal por producto, alerta de posibles faltantes y simulación de descuentos frente a existencias.</li>
        <li><b>Adaptación requerida:</b> Separar línea escolar de oficina, incorporar insumos críticos (papel, tinta y tóner) y habilitar vista diaria para semanas de matrículas y entregas institucionales.</li>
        <li><b>Control operativo:</b> Permitir corrección manual de pedidos cuando cambien las listas de útiles o los precios del proveedor.</li>
      </ul>
    </div>
    <div class="card teal">
      <div class="card-title">2. Sector Mueblería y Tecnología (EMP-03, EMP-04)</div>
      <ul class="bullets">
        <li><b>Lo más valorado:</b> Clasificación de productos por rotación, pronóstico por sucursal y alertas de sobrestock para muebles de baja salida en exhibición.</li>
        <li><b>Adaptación requerida:</b> Diferenciar ventas al contado vs. crédito/cuotas, agrupar resultados por familia de muebles y unificar el catálogo entre sucursales.</li>
        <li><b>Operación multi-sucursal:</b> Integrar inventario en bodega, entregas pendientes, traslados entre locales y registro de pedidos sin stock.</li>
      </ul>
    </div>
  </div>

  <div class="card teal">
    <div class="card-title">Conclusiones</div>
    <ul class="bullets">
      <li>En los últimos 30 días de ventas simuladas, el pronóstico tuvo un error porcentual medio del 8,09 %. El error cuadrático (RMSE) bajó un 30,3 % frente al modelo inicial. Falta medir el resultado con ventas de los locales.</li>
      <li>Las cuatro entrevistas dieron una valoración media de 4,65 sobre 5. Las dos papelerías ofrecieron compartir registros. En Bizancio, el envío de datos de ambas sucursales depende de la autorización de administración.</li>
      <li>Para las papelerías, la primera prueba debería cubrir la temporada escolar y los insumos de impresión. En Bizancio conviene distinguir ventas a crédito y al contado y revisar si otra sucursal tiene el artículo antes de pedirlo al proveedor.</li>
    </ul>
  </div>

  <div class="card">
    <div class="card-title">Referencias Bibliográficas (Formato APA 7.ª Edición)</div>
    <div class="ref-list">
      <div>• Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324</div>
      <div>• Cortes, C., &amp; Vapnik, V. (1995). Support-vector networks. <i>Machine Learning</i>, 20(3), 273–297. https://doi.org/10.1007/BF00994018</div>
      <div>• Dingdong Limited. (2025). <i>FreshRetailNet-50K: A dataset for censored demand forecasting in fresh retail</i> [Conjunto de datos]. Hugging Face. https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K</div>
      <div>• Hyndman, R. J., &amp; Athanasopoulos, G. (2021). <i>Forecasting: Principles and practice</i> (3rd ed.). OTexts. https://otexts.com/fpp3/</div>
      <div>• Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &amp; Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.</div>
      <div>• Smola, A. J., &amp; Schölkopf, B. (2004). A tutorial on support vector regression. <i>Statistics and Computing</i>, 14(3), 199–222. https://doi.org/10.1023/B:STCO.0000035301.49549.88</div>
      <div>• Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Ogilvie, P., Parkhe, M., Xie, F., &amp; Zumar, C. (2018). Accelerating the machine learning lifecycle with MLflow. <i>IEEE Data Engineering Bulletin</i>, 41(4), 39–45.</div>
    </div>
  </div>

  <div class="footer">
    <span>Universidad Politécnica Salesiana • Conclusiones y Referencias APA (Actividad 3.7)</span>
    <span>Página 3 / 7 — Hoja de Ruta y Cierre Consolidado</span>
  </div>
</div>

<!-- ==================== ANEXOS 1 A 4 (FICHAS INDIVIDUALES) ==================== -->
{"".join(anexos_html)}

</body>
</html>
"""

    out_html = REP_DIR / "Informe_Consolidado_Feedback_Empresas.html"
    out_html.write_text(informe_html, encoding="utf-8")

    print("Carpetas individuales creadas en:", EMP_ROOT)
    print("Informe consolidado HTML:", out_html)


if __name__ == "__main__":
    main()
