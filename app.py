"""
Веб-приложение: Моделирование влияния внешнеэкономических факторов на темп прироста
импорта HS 16–22 в экономике РБ.

Зависимая переменная — темп прироста импорта HS 16–22, %.
Независимые факторы отбираются по корреляционной матрице (см. main.py).
"""
import os, sys, warnings, re
import streamlit as st
st.set_page_config(page_title="Импорт HS 16–22 и факторы", layout="wide")

import os
if not os.path.exists(".streamlit"):
    os.makedirs(".streamlit")
with open(".streamlit/config.toml", "w") as f:
    f.write("""
[theme]
base="light"
primaryColor="#0D47A1"
backgroundColor="#F9FAFB"
secondaryBackgroundColor="#F3F4F6"
textColor="#111827"
font="sans serif"
""")

def _auto_label(v):
    m_ = re.fullmatch(r"(y|GDP|D_krizis|FAO|REER_IPC|REER_PPI)_L(\d)", v)
    if not m_:
        return v
    base_ = {"y": "Импорт", "GDP": "ВВП", "D_krizis": "Кризис",
             "FAO": "Цены FAO", "REER_IPC": "РЭК (ИПЦ)", "REER_PPI": "РЭК (ИЦП)"}[m_.group(1)]
    return f"{base_}, лаг {m_.group(2)}"


def _disp(var):
    """Отображаемое имя регрессора: y_L2 -> IMP_L2."""
    return var.replace("y_L", "IMP_L")


def explain_card(items):
    """Карточка с пояснением в стиле блока «Ключевые показатели эффективности модели»."""
    body = "".join(
        f'<p style="margin:0 0 .6rem 0;color:#111827"><b>{t}</b>: {x}</p>' for t, x in items)
    st.markdown(f'<div class="card">{body}</div>', unsafe_allow_html=True)


import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64

def get_base64_img(path):
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(base_dir, path), os.path.join(os.getcwd(), path)]
        for p in candidates:
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return base64.b64encode(f.read()).decode()
    except Exception:
        return ""
    return ""

# Кодируем иконки
icon_ok = get_base64_img("ok.png")
icon_fail = get_base64_img("fail.png")

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from main import R_THRESHOLD, R_COLLINEAR, MAX_FACTORS, recursive_forecast, IMPULSE_CONTROLS, forecast_interval
DATA_PATH = os.path.join(os.path.dirname(__file__), "data.xlsx")

# Зависимая переменная и кандидаты в независимые факторы (см. main.py)
DEPENDENT = "IMP"
FACTORS = ["GDP", "FAO", "REER_IPC", "REER_PPI"]
EXTRAS = ["D_krizis"]

@st.cache_data
def run_model():
    from main import (
        load_and_prepare_data,
        build_correlation_matrices,
        screen_factors_by_correlation,
        test_all_stationarity,
        select_ardl_structure,
        fit_ardl,
        run_full_diagnostics,
        get_permanent_controls,
        model_vif,
    )
    df, df_levels = load_and_prepare_data(DATA_PATH)

    # Две корреляционные матрицы: по уровням (как в Excel) и по рядам модели
    corr_matrices = build_correlation_matrices(df, df_levels)

    # Отбор независимых факторов по корреляционной матрице
    permanent_controls = get_permanent_controls(df)
    screen = screen_factors_by_correlation(
        df, dependent=DEPENDENT, candidates=FACTORS,
        r_threshold=R_THRESHOLD, r_collinear=R_COLLINEAR, controls=list(EXTRAS),
        corr=corr_matrices["model"],
    )

    # Непрерывные факторы — с лагами; фиктивные — отдельно (лаги 0..1 либо исключение)
    selected_dummies = [f for f in screen["selected"]
                        if re.fullmatch(r"d_\w+", str(f).lower().strip())]
    independents_all = [f for f in screen["selected"] if f not in selected_dummies]
    extras_all = selected_dummies + permanent_controls

    # ADF — только для переменных модели (зависимая + отобранные непрерывные факторы)
    stat_results = test_all_stationarity(df, columns=[DEPENDENT] + independents_all)

    # ARDL: систематический выбор порядков лагов (AR-часть обязательна)
    structure = select_ardl_structure(
        df, dependent=DEPENDENT, independents=independents_all, extras=extras_all,
        controls=permanent_controls,
    )
    # в итоговую модель входят только значимые факторы (незначимые выведены при отборе)
    independents = structure["independents"]
    extras = structure["extras"]
    ardl = fit_ardl(
        df, dependent=DEPENDENT, independents=structure["pool"], extras=extras_all,
        p=structure["p"], q_map=structure["q_map"], e_map=structure["e_map"],
    )
    diag = run_full_diagnostics(ardl["residuals"], ardl["fittedvalues"])
    # VIF — по регрессорам итогового уравнения
    vif_results = model_vif(ardl)
    return (df, df_levels, corr_matrices, stat_results, vif_results, ardl, diag,
            screen, independents, extras, structure)

st.set_page_config(
    page_title="Импорт HS 16–22 и факторы",
    page_icon="",
    layout="wide",
)

# ГЛОБАЛЬНЫЕ СТИЛИ (CSS)
st.markdown("""
<style>
/* ГЛОБАЛЬНЫЙ СБРОС ТЕМНОЙ ТЕМЫ */
.stApp, [data-testid="stAppViewContainer"] { 
    background-color: #F9FAFB !important; 
    color: #111827 !important; 
}
[data-testid="stHeader"] { visibility: hidden; height: 0px; }
.block-container { padding-top: 2rem !important; }

/* Сайдбар (Боковая панель) */
section[data-testid="stSidebar"] { 
    background-color: #F3F4F6 !important; 
    border-right: 1px solid #e2e8f0;
}
section[data-testid="stSidebar"] * { 
    color: #111827 !important; 
}
            
/* ЗАГОЛОВКИ */
h1, h2, h3, h4, [data-testid="stMarkdownContainer"] h1, 
[data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3 { 
    color: #0D47A1 !important; 
    font-weight: 700 !important; 
}
            
/* ТАБЛИЦЫ */
/* Шапка таблицы */
[data-testid="stDataFrame"] table thead th,
[data-testid="stDataFrame"] div[data-baseweb="table"] th,
.stDataFrame table th,
.stDataFrame thead th {
    background-color: #F3F4F6 !important; /* Светло-серый */
    color: #111827 !important;            /* Черный текст */
    font-weight: 600 !important;
    border-bottom: 2px solid #0D47A1 !important;
    border-color: #e5e7eb !important;
}
            
/* Тело таблицы */
[data-testid="stDataFrame"] table tbody td,
[data-testid="stDataFrame"] div[data-baseweb="table"] td,
.stDataFrame table td,
.stDataFrame tbody td {
    background-color: #FFFFFF !important; /* Белый фон */
    color: #111827 !important;            /* Черный текст */
    border-bottom: 1px solid #f0f0f0 !important;
    font-size: 16px !important;
}
            
/* Эффект наведения на строку */
[data-testid="stDataFrame"] table tbody tr:hover td {
    background-color: #F8F9FA !important;
}
            
[data-theme="dark"], [class*="dark"] {
    background-color: #E8E9EC !important;
    color: #111827 !important;
}
[data-theme="dark"] * {
    color: #111827 !important;
    background-color: #E8E9EC !important;
}

/* СЛАЙДЕРЫ */
div[data-baseweb="slider"] > div > div > div > div { 
    background-color: #0D47A1 !important; 
    height: 6px !important; 
    border-radius: 3px !important;
}
div[role="slider"] { 
    background-color: #0D47A1 !important; 
    border: 3px solid #FFFFFF !important; 
    border-radius: 50% !important; 
    width: 20px !important; 
    height: 20px !important; 
    margin-top: -7px !important; 
    cursor: grab !important; 
    box-shadow: 0 2px 6px rgba(0,0,0,0.2) !important;
}
div[role="slider"]:hover { 
    background-color: #0D47A1 !important; 
    border-color: #E3F2FD !important;
}
            
/* КАРТОЧКИ */
.card { 
    background-color: #FFFFFF !important; 
    border: 1px solid #d1d5db !important; 
    border-radius: 12px !important; 
    padding: 20px !important; 
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1) !important; 
    color: #111827 !important;
}
            
/* МЕТРИКИ */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important; 
    border: 1px solid #d1d5db !important;
    border-radius: 12px !important;
    padding: 20px !important;
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1) !important;
}

/* Текст метрик (заголовки и значения) */
div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #4B5563 !important; /* Серый заголовок */
    font-weight: 600 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #111827 !important; /* Черное значение */
    font-weight: 800 !important;
}

/* ЭКСПАНДЕРЫ */
[data-testid="stExpander"] { 
    background-color: #FFFFFF !important; 
    border: 1px solid #d1d5db !important; 
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary span { 
    color: #111827 !important; 
    font-weight: 600 !important;
}

/* ЦВЕТА ТЕКСТА */
.green { color: #2E7D32 !important; }
.red   { color: #C62828 !important; }
.muted { color: #4B5563 !important; }
            
/* ИКОНКИ */
.mnk-card img { 
    background: transparent !important; 
    border: none !important; 
    box-shadow: none !important;
}
.badge-ok   { color: #2E7D32 !important; font-weight: 700; }
.badge-fail { color: #C62828 !important; font-weight: 700; }
            
/* Выравнивание нижних карточек */
div[data-testid="column"] {
    height: 100% !important;
}
div[data-testid="column"] .card {
    height: 100% !important; /* Карточка растягивается на всю высоту колонки */
    display: flex;
    flex-direction: column;
}
.card > div {
    flex-grow: 1 !important;
}
</style>
""", unsafe_allow_html=True)

with st.spinner("Загрузка данных, корреляционный отбор факторов и расчёт модели ARDL..."):
    (df, df_levels, corr_matrices, stat_results, vif_results, ardl, diag,
     screen, independents, extras, structure) = run_model()

params = ardl["params"]
pvalues = ardl["pvalues"]
CONTROLS = [c for c in extras if c in IMPULSE_CONTROLS or c == "D_2008"]   # постоянные контроли без сценариев
fitted = ardl["fittedvalues"]
resid = ardl["residuals"]

# Базовые значения сценария = последние фактические данные (продолжение тренда)
LAST_YEAR = int(df.index[-1])
FORECAST_YEAR = LAST_YEAR + 1

FACTOR_LABELS = {
    "GDP": "Темп прироста ВВП",
    "FAO": "Темп прироста индекса FAO",
    "REER_IPC": "Реальный эффективный курс по ИПЦ",
    "REER_PPI": "Реальный эффективный курс по ИЦП",
}


def factor_bounds(series):
    """Диапазон ползунка по фактическим значениям ряда."""
    lo = float(np.nanmin(series)) - 5.0
    hi = float(np.nanmax(series)) + 5.0
    return (float(min(lo, -10.0)), float(max(hi, 10.0)))


with st.sidebar:
    st.markdown("## НАВИГАЦИЯ")
    page = st.radio("Навигация", ["Симулятор", "Техпаспорт модели"], label_visibility="hidden")
    st.markdown("---")
    st.markdown("## ПАРАМЕТРЫ СЦЕНАРИЯ")
    _y_lags = [int(k.split("_L")[1]) for k in params if k.startswith("y_L")]
    _d_lags = [int(k.split("_L")[1]) if "_L" in k else 0 for k in params if k.startswith("D_krizis")]
    with st.expander("Как работает сценарий"):
        st.markdown(
            f"Прогноз строится **на 4 года вперёд ({FORECAST_YEAR}–{FORECAST_YEAR + 3})** и считается **рекурсивно**: "
            "уравнение модели применяется год за годом, а прогноз одного года становится исходными данными для следующего.\n\n"
            "**Ползунки ВВП.** Для каждого прогнозного года задаётся свой темп роста ВВП.\n\n"
            "**Кризисные годы.** Выбор 0/1 — считать ли год кризисным; показаны только те годы, отметка которых влияет на прогноз.\n\n"
            + (f"**Почему кризис влияет с задержкой.** В модели кризисная переменная входит с лагом {max(_d_lags)}: "
               f"кризисный год t−{max(_d_lags)} меняет прогноз года t. Поэтому кризис, заданный для {FORECAST_YEAR}, "
               f"повлияет на {FORECAST_YEAR + max(_d_lags)} год, а кризис {FORECAST_YEAR + 1}-го — на {FORECAST_YEAR + 1 + max(_d_lags)} год; "
               f"прогноз {FORECAST_YEAR}–{FORECAST_YEAR + max(_d_lags) - 1} гг. использует фактические кризисные годы {LAST_YEAR - max(_d_lags) + 1}–{LAST_YEAR}.\n\n"
               if _d_lags and max(_d_lags) > 0 else "")
            + (f"**Лаг импорта.** Импорт входит с лагом {max(_y_lags)}: для первых прогнозных лет берутся фактические значения, "
               "далее — собственные прогнозы модели." if _y_lags else ""))
    header_style = (
        "margin-top:20px; margin-bottom:5px; border-bottom:2px solid #0D47A1; "
        "padding-bottom:5px; font-weight:bold; color:#111827; "
    )
    # Сценарий строится динамически — под те факторы, которые прошли отбор.
    # Прогноз считается РЕКУРСИВНО на 4 года: уравнение ARDL применяется
    # шаг за шагом, оценённое значение t+1 становится y(t) при расчёте t+2.
    HORIZON = 4
    scenario = {}
    for f in independents:
        st.markdown(f"<div style='{header_style}'>{FACTOR_LABELS.get(f, f)}:</div>",
                    unsafe_allow_html=True)
        lo, hi = factor_bounds(df[f])
        base_val = float(df[f].iloc[-1])
        scenario[f] = [
            st.slider(f"{FACTOR_LABELS.get(f, f)}, {FORECAST_YEAR + i}, %",
                      -50.0, 50.0, round(base_val, 1), 0.1, key=f"sc_{f}_{i}")
            for i in range(HORIZON)
        ]
    for f in [e for e in extras if e not in CONTROLS]:
        st.markdown(f"<div style='{header_style}'>Кризисные годы:</div>", unsafe_allow_html=True)
        last_val = int(df[f].iloc[-1]) if f in df.columns else 0
        # отметка года влияет на прогноз, только если год + минимальный лаг укладывается в горизонт
        _min_lag = min(_d_lags) if _d_lags else 0
        n_d = max(1, HORIZON - _min_lag)
        d_vals = [st.selectbox(f"{f}: {FORECAST_YEAR + i}", [0, 1],
                               index=(last_val if i == 0 else 0), key=f"sc_{f}_{i}")
                  for i in range(n_d)]
        if n_d < HORIZON:
            st.caption(f"Отметки за {FORECAST_YEAR + n_d}–{FORECAST_YEAR + HORIZON - 1} гг. на прогноз до "
                       f"{FORECAST_YEAR + HORIZON - 1} г. не влияют (лаг {_min_lag}).")
        scenario[f] = d_vals + [0] * (HORIZON - n_d)

# Импульсные контроли (например, I2009) в будущем равны нулю
for f in [e for e in extras if e in CONTROLS]:
    scenario[f] = [0] * HORIZON

# Рекурсивный прогноз ARDL на HORIZON шагов + разложение по вкладам
forecast_path, forecast_components = recursive_forecast(
    params, df, DEPENDENT,
    factor_paths={f: scenario[f] for f in independents},
    dummy_paths={d: scenario[d] for d in extras},
    horizon=HORIZON,
    with_components=True,
)
forecast_gdp = round(forecast_path[0], 3)      # прогноз на ближайший год
baseline_gdp = float(df[DEPENDENT].iloc[-1])
delta_vs_last = forecast_gdp - baseline_gdp

# Цвета для графиков
PLOT_BG = "#E8E9EC"
PLOT_BG2 = "#F5F6F8"
GRID_CLR = "#C8CDD6"
FONT_CLR = "#111827"

def light_layout(fig, height=400):
    fig.update_layout(
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG2,
        font=dict(color=FONT_CLR, size=12),
        legend=dict(bgcolor="#FFFFFF", bordercolor="#b0b4bc", font=dict(color=FONT_CLR)),
        height=height, margin=dict(l=50, r=20, t=40, b=50),
    )
    for ax_key in [k for k in fig.layout if k.startswith(("xaxis", "yaxis"))]:
        fig.layout[ax_key].update(
            gridcolor=GRID_CLR, linecolor="#9CA3AF", 
            tickfont=dict(color=FONT_CLR), title_font=dict(color=FONT_CLR),
            zerolinecolor="#9CA3AF",
        )
    return fig


# PAGE 1 — Симулятор

if page == "Симулятор":
    st.markdown("# Прогнозирование импорта продукции пищевой промышленности в условиях экономической нестабильности")
    st.markdown(f'<p style="color:#4B5563">Интерактивный симулятор ARDL: зависимая переменная — темп прироста импорта, % · 2002–{LAST_YEAR}</p>', unsafe_allow_html=True)
    st.markdown("---")

    # Определение цветов
    forecast_color = "#2E7D32" if forecast_gdp >= 0 else "#C62828"
    arrow_color = "#2E7D32" if delta_vs_last >= 0 else "#C62828"
    arrow_symbol = "▲" if delta_vs_last >= 0 else "▼"
    r2 = ardl["rsquared"]

    c1, c2, c3 = st.columns(3)
    # Определяем цвета: зеленый если плюс, красный если минус
    forecast_color = "#2E7D32" if forecast_gdp >= 0 else "#C62828"
    arrow_color    = "#2E7D32" if delta_vs_last >= 0 else "#C62828"
    arrow_symbol   = "▲" if delta_vs_last >= 0 else "▼"
    
    # Используем INLINE STYLES для гарантии цвета
    with c1:
        st.markdown(f"""<div class="card" style="text-align:center">
             <div class="muted">Моделируемый темп прироста импорта</div>
             <div style="font-size:2.8rem;font-weight:800;color:{forecast_color}">{forecast_gdp:+.2f}%</div>
             <div style="margin-top:6px">
                 <span style="color:{arrow_color}">{arrow_symbol}</span>
                 <span class="muted"> Отклонение от базы: </span>
                 <span style="color:{arrow_color}">{delta_vs_last:+.2f}%</span>
             </div> </div>""", unsafe_allow_html=True)
    
    with c2:
        st.markdown(f"""<div class="card" style="text-align:center">
             <div class="muted">Базовый уровень (Факт {LAST_YEAR})</div>
             <div style="font-size:2.8rem;font-weight:800;color:#0D47A1">{baseline_gdp:+.2f}%</div>
             <div class="muted" style="margin-top:6px">Текущая точка отсчета</div> </div>""", unsafe_allow_html=True)    
   
    with c3:
        r2 = ardl["rsquared"]
        st.markdown(f"""<div class="card" style="text-align:center">
             <div class="muted">Сила объяснения модели</div>
             <div style="font-size:2.8rem;font-weight:800;color:#2E7D32">R² = {r2:.4f}</div>
             <div class="muted" style="margin-top:6px">Доля объяснённой вариации</div> </div>""", unsafe_allow_html=True)
    st.markdown(" ")

    # Живая интерпретация
    # Кандидаты на "доминирующий фактор": только экономические факторы
    # (без константы, авторегрессионных лагов и фиктивных переменных)
    dom_candidates = [(v, c) for v, c in params.items()
                      if v != "const" and not v.startswith("D_") and not v.startswith("y_L")
                      and v not in CONTROLS]
    dom = max(dom_candidates, key=lambda x: abs(x[1]))
    dom_names = {"GDP": "темп прироста ВВП", "FAO": "мировые цены на продовольствие (FAO)",
                 "REER_IPC": "реальный эффективный курс (по ИПЦ)",
                 "REER_PPI": "реальный эффективный курс (по ИЦП)"}
    dom_base = dom[0].split("_L")[0] if "_L" in dom[0] else dom[0]
    dom_lbl  = dom_names.get(dom_base, dom_base)
    inp_text = "; ".join(
        f"{FACTOR_LABELS.get(k, k)}: " + ", ".join(f"{x:+.1f}% ({FORECAST_YEAR + i})" for i, x in enumerate(v))
        for k, v in scenario.items() if not k.startswith("D_") and k not in CONTROLS
    ) + ("; " if any(not k.startswith("D_") and k not in CONTROLS for k in scenario) else "") + "; ".join(
        "кризисные годы: " + (", ".join(str(FORECAST_YEAR + i) for i, x in enumerate(v) if x) or "нет")
        for k, v in scenario.items() if k.startswith("D_")
    )
    gdp_color = "#2E7D32" if forecast_gdp >= 0 else "#C62828"

    # УМНАЯ ИНТЕРПРЕТАЦИЯ в зависимости от сценария
    if forecast_gdp >= 0 and delta_vs_last >= 0:
        # Положительный рост + ускорение
        dynamics_text = "наблюдается <b>положительная динамика с ускорением</b> относительно базового уровня"
    elif forecast_gdp >= 0 and delta_vs_last < 0:
        # Положительный рост, но замедление
        dynamics_text = "наблюдается <b>положительная динамика, но с замедлением</b> относительно базового уровня"
    elif forecast_gdp < 0 and delta_vs_last >= 0:
        # Отрицательный рост, но лучше базы (улучшение)
        dynamics_text = "наблюдается <b>отрицательная динамика, но с улучшением</b> относительно базового уровня"
    else:
        # forecast_gdp < 0 and delta_vs_last < 0
        # Отрицательный рост + ухудшение
        dynamics_text = "наблюдается <b>отрицательная динамика с ухудшением</b> относительно базового уровня"

    st.markdown(f"""<div class="card">
         <b>Живая интерпретация</b> <br><br>
         <span style="color:#111827">
        При заданных параметрах (<i>{inp_text}</i>), прогнозируемый темп прироста импорта
        HS 16–22 на {FORECAST_YEAR} год составит
         <span style="color:{gdp_color}"><b>{forecast_gdp:+.2f}%</b></span> — {dynamics_text}.
        Главный экономический фактор модели — <b>«{dom_lbl}»</b> (коэффициент {dom[1]:.4f}).
         </span>
     </div>""", unsafe_allow_html=True)

    # Советы аналитика
    gdp_coef = params.get("GDP_L0")
    fao_coef = params.get("FAO_L0") or params.get("FAO_L1")
    reer_coef = params.get("REER_IPC_L0")
    coef_txt = f"{gdp_coef:+.4f}" if gdp_coef is not None else "н/д"

    if forecast_gdp < 0:
        adv = (f"Для восстановления импорта нужен рост внутреннего спроса: рост ВВП на 1 % "
               f"добавляет к темпу прироста импорта {coef_txt} п.п. ")
    else:
        adv = (f"Главный драйвер импорта — внутренний спрос: рост ВВП на 1 % "
               f"добавляет к темпу прироста импорта {coef_txt} п.п. ")
    if fao_coef is not None:
        adv += (f"Рост мировых цен на продовольствие (индекс FAO) поддерживает импорт "
                f"(коэффициент {fao_coef:+.4f}). ")
    if reer_coef is not None:
        adv += (f"Реальное укрепление рубля (рост РЭК по ИПЦ) удешевляет импорт и ускоряет его рост "
                f"(коэффициент {reer_coef:+.4f}). ")

    crisis = df[df["D_krizis"] == 1][DEPENDENT]
    normal = df[df["D_krizis"] == 0][DEPENDENT]
    d_keys = [k for k in params if k.startswith("D_krizis")]
    if d_keys:
        risk = " ".join(
            (f"Кризисный год в текущем периоде меняет темп прироста импорта на {params[k]:+.2f} п.п. "
             if k == "D_krizis" else
             f"Если кризисным был год t−{k.split('_L')[1]}, прогноз на год t выше на {params[k]:+.2f} п.п. при прочих равных условиях "
             "(эффект восстановления после кризиса). Это добавка к темпу прироста, а не сам темп. ")
            for k in d_keys)
    elif len(crisis) > 0 and len(normal) > 0:
        risk = (f"В кризисные годы импорт сокращался в среднем на {abs(crisis.mean()):.1f} п.п. "
                f"(против +{normal.mean():.1f} п.п. в обычные годы) — это главный риск "
                "для импорта. ")
    else:
        risk = "Сокращение внутреннего спроса — главный риск для импорта. "
    if d_keys and "D_krizis" not in params:
        risk += "В год кризиса импорт снижается через ВВП: кризисная отметка сама действует только с лагом. "
    if reer_coef is not None:
        risk += ("Сильнее всего импорт сжимается при одновременном падении темпа роста ВВП и "
                 "реальном ослаблении рубля (снижении РЭК). ")
    else:
        risk += "Падение темпа роста ВВП — главный риск для импорта в этой модели. "

    cs1, cs2 = st.columns(2)
    with cs1:
        st.markdown(f"""
         <div class="card mnk-card" style="height:100%; min-height:200px;">
             <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                 <img src="data:image/png;base64,{icon_ok}" width="26" height="26" style="background:transparent;border:none;box-shadow:none;">
                 <b style="color:#2E7D32;text-transform:uppercase;letter-spacing:1px;font-size:0.9rem;">РЕКОМЕНДАЦИИ</b>
             </div>
             <div style="flex-grow:1;">
                 <span style="color:#111827">{adv}</span>
             </div>
         </div>
         """, unsafe_allow_html=True)
    with cs2:
        st.markdown(f"""
         <div class="card mnk-card" style="height:100%; min-height:200px;">
             <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                 <img src="data:image/png;base64,{icon_fail}" width="26" height="26" style="background:transparent;border:none;box-shadow:none;">
                 <b style="color:#C62828;text-transform:uppercase;letter-spacing:1px;font-size:0.9rem;">ПРЕДУПРЕЖДЕНИЯ</b>
             </div>
             <div style="flex-grow:1;">
                 <span style="color:#111827">{risk}</span>
             </div>
         </div>
         
     """, unsafe_allow_html=True)
    st.markdown("<div style='clear:both;'></div>", unsafe_allow_html=True)

    st.markdown("---")

    # Графики
    st.markdown("### Моделирование отклонения от исторического тренда")
    hist_idx = [str(y) for y in df.index]
    hist_y = df[DEPENDENT].tolist()
    fit_idx = [str(i) for i in fitted.index]
    fit_y = fitted.tolist()

    # Интервальный прогноз (метод Монте-Карло); уровень доверия выбирается в блоке «Интервальный прогноз»
    pi_levels = {"80%": 0.80, "90%": 0.90, "95%": 0.95}
    pi_label = st.session_state.get("pi_level", "80%")
    pi_res = forecast_interval(
        ardl, df, DEPENDENT,
        factor_paths={f: scenario[f] for f in independents},
        dummy_paths={d: scenario[d] for d in extras},
        horizon=HORIZON, levels=tuple(pi_levels.values()),
    )
    pi_band = pi_res["levels"][pi_levels[pi_label]]

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=hist_idx, y=hist_y, mode="lines+markers", name="История (факт)", line=dict(color="#0D47A1", width=3), marker=dict(size=6, color="#0D47A1")))
    fig1.add_trace(go.Scatter(x=fit_idx, y=fit_y, mode="lines", name="Модель (ARDL)", line=dict(color="#2E7D32", width=2.5, dash="dot")))
    fc_years = [str(FORECAST_YEAR + i) for i in range(HORIZON)]
    fig1.add_trace(go.Scatter(x=[hist_idx[-1]] + fc_years, y=[hist_y[-1]] + list(pi_band["upper"]),
                              mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=[hist_idx[-1]] + fc_years, y=[hist_y[-1]] + list(pi_band["lower"]),
                              mode="lines", line=dict(width=0), fill="tonexty",
                              fillcolor="rgba(230,81,0,0.15)", name=f"Интервал {pi_label}", hoverinfo="skip"))
    fig1.add_trace(go.Scatter(x=[hist_idx[-1]] + fc_years, y=[hist_y[-1]] + list(forecast_path), mode="lines+markers", name="Прогноз ARDL (рекурсивный)", line=dict(color="#E65100", width=3, dash="dash"), marker=dict(size=12, symbol="diamond", color="#E65100")))
    fig1.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)
    fig1.update_xaxes(type="category", title_text="Период", title_font=dict(color=FONT_CLR), tickfont=dict(color=FONT_CLR))
    fig1.update_yaxes(title_text="Темп прироста импорта, %", title_font=dict(color=FONT_CLR), tickfont=dict(color=FONT_CLR))
    light_layout(fig1, 460)
    st.plotly_chart(fig1, width="stretch")

    st.markdown("### Интервальный прогноз")
    pi_choice = st.radio("Уровень доверия", list(pi_levels), horizontal=True, key="pi_level")
    pi_sel = pi_res["levels"][pi_levels[pi_choice]]
    pi_tbl = pd.DataFrame({
        "Год": [FORECAST_YEAR + i for i in range(HORIZON)],
        "Прогноз, %": np.round(forecast_path, 2),
        "Нижняя граница, %": np.round(pi_sel["lower"], 2),
        "Верхняя граница, %": np.round(pi_sel["upper"], 2),
    })
    st.dataframe(pi_tbl, width="stretch", hide_index=True)
    st.caption("Интервал рассчитан методом Монте-Карло (20 000 траекторий): учтены неопределённость оценок "
               "коэффициентов и накопление ошибки при рекурсивном расчёте.")

    st.markdown("### Сопоставление: Базовый факт vs Сценарный расчет")
    fig2 = go.Figure(data=[
        go.Bar(name=f"Фактический уровень ({LAST_YEAR})", x=["База (Факт)"], y=[baseline_gdp], marker_color="#0D47A1", text=[f"{baseline_gdp:.2f}%"], textposition="outside", textfont=dict(color=FONT_CLR)),
        go.Bar(name="Результат ваших настроек", x=["Ваш сценарий"], y=[forecast_gdp], marker_color="#2E7D32" if forecast_gdp >= 0 else "#C62828", text=[f"{forecast_gdp:.2f}%"], textposition="outside", textfont=dict(color=FONT_CLR)),
    ])
    fig2.update_layout(barmode="group")
    light_layout(fig2, 360)
    st.plotly_chart(fig2, width="stretch")

    # Разложение прогноза на вклады слагаемых уравнения ARDL
    st.markdown(f"### Из чего складывается прогноз на {FORECAST_YEAR} год")
    comp_labels = {
        "const": "Автономная динамика",
        "y_L1": "Импорт, лаг 1",
        "GDP_L0": "ВВП, текущий год",
        "D_krizis": "Кризисный год",
        "I2009": "Кризис 2009 г. (импульс)",
    }
    comp = forecast_components[0]
    comp_names, comp_vals = [], []
    for var, val in comp.items():
        if var in CONTROLS:
            continue
        comp_names.append(comp_labels.get(var) or _auto_label(var))
        comp_vals.append(float(val))
    fig3 = go.Figure(data=[go.Bar(
        x=comp_names, y=comp_vals,
        marker_color=["#1565C0" if v >= 0 else "#C62828" for v in comp_vals],
        text=[f"{v:+.2f}" for v in comp_vals], textposition="outside",
        textfont=dict(color=FONT_CLR),
    )])
    fig3.add_hline(y=0, line_color="#9CA3AF", line_width=1)
    fig3.update_yaxes(title_text="Вклад в темп прироста импорта, п.п.", title_font=dict(color=FONT_CLR))
    fig3.update_xaxes(tickfont=dict(color=FONT_CLR, size=11))
    light_layout(fig3, 340)
    st.plotly_chart(fig3, width="stretch")
    st.markdown(
        f'<div class="muted" style="font-size:.85rem">Сумма вкладов = {sum(comp_vals):+.2f}% — '
        f'прогноз темпа прироста импорта на {FORECAST_YEAR} год при заданном сценарии.</div>',
        unsafe_allow_html=True)


# PAGE 2 — Технический паспорт

else:
    st.markdown("# Технический паспорт модели")
    st.markdown(f'<p style="color:#4B5563">Отбор факторов, коэффициенты, диагностика, остатки и исходные данные · 2002–{LAST_YEAR}</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Корреляционный отбор независимых факторов")
    st.markdown(
        f'<p style="color:#4B5563">Зависимая переменная — <b>темп прироста импорта HS 16–22, %</b>. '
        f'Правило отбора: фактор проходит, если |r| с зависимой ≥ {screen["r_threshold"]:.2f} '
        f'<b>и</b> эта связь <b>сильнее</b> его связи с любым другим фактором-кандидатом '
        f'(|r(фактор, зависимая)| &gt; max|r(фактор, прочие)|) — именно тогда выбранные факторы '
        f'взаимно независимы. Из прошедших отбор оставляется не более {screen["max_factors"]} факторов: '
        f'выборка мала (n = 20, 2002–2021).</p>', unsafe_allow_html=True)

    screen_rows = []
    for row in screen["table"]:
        included = row["factor"] in screen["selected"]
        screen_rows.append({
            "Фактор": row["factor"],
            "r с зависимой": f"{row['r_dependent']:+.3f}",
            "P-значение": f"{row['p_value']:.4f}",
            "max |r| с др. факторами": f"{row['max_abs_r_others']:.3f} ({row['max_abs_r_partner']})",
            "Решение": "✅ включён" if included else "❌ исключён",
            "Основание": row["reason"],
        })
    st.dataframe(pd.DataFrame(screen_rows), width="stretch", hide_index=True)
    st.markdown(f'<div class="muted" style="font-size:.9rem">Отобранные факторы: '
                f'<b>{", ".join(screen["selected"])}</b>; '
                f'в ARDL с лагами: <b>{", ".join(independents) or "нет"}</b>; '
                f'фиктивные: <b>{", ".join(extras) or "нет"}</b></div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### Математическая модель ARDL")
    fparts = [f"{coef:+.4f}" if var == "const" else f"{coef:+.4f}·{_disp(var)}" for var, coef in params.items()]
    formula_str = "IMP = " + "  ".join(fparts)
    st.markdown(f'<div style="background-color:#F0F4FF; border-left:4px solid #0D47A1; border-radius:6px; padding:14px 18px; font-family:monospace; font-size:1rem; color:#111827; margin-bottom:16px;">{formula_str}</div>', unsafe_allow_html=True)

    # Таблица коэффициентов
    var_desc = {
         "GDP_L0":      "Темп прироста ВВП (лаг 0)",
         "GDP_L1":      "Темп прироста ВВП (лаг 1)",
         "FAO_L1":      "Индекс цен FAO (лаг 1)",
         "REER_IPC_L0": "РЭК по ИПЦ (лаг 0)",
         "REER_PPI_L0": "РЭК по ИЦП (лаг 0)",
         "D_krizis":    "Кризисные годы (лаг 0)",
         "D_krizis_L1": "Кризисные годы (лаг 1)",
         "I2009":       "Импульсная переменная",
         "const":       "Константа",
    }
    rows = []
    for var, coef in params.items():
        pval  = pvalues.get(var, np.nan)
        stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
        # Авторегрессионные лаги подписываем отдельно
        if var.startswith("y_L"):
            lag_n = var.split("_L")[1]
            desc = f"Темп прироста импорта (лаг {lag_n})"
        else:
            desc = var_desc.get(var) or _auto_label(var)
            if var.startswith("D_krizis_L"):
                desc = f"Кризисные годы (лаг {var.split('_L')[1]})"
        rows.append({
             "Переменная": _disp(var),
             "Описание":   desc,
             "Коэф-т":     f"{coef:.4f}",
             "P-значение": f"{pval:.4f}",
             "Знач-ть":    stars,
             "Статус":     "Значим" if pval < 0.10 else "Незначим",
        })
    coef_df = pd.DataFrame(rows)

    def style_coef(row):
        # Базовый стиль: белый фон, черный текст
        base = "color: #111827; background-color: #FFFFFF; "
    
        # Если значим — бледный зеленый
        if "Значим" in str(row["Статус"]):
            return [base + "background-color:#E8F5E9"] * len(row) # Было #D4EDDA
    
        # Если незначим — бледный красный
        return [base + "background-color:#FFEBEE"] * len(row)

    # Cветлые стили для этой таблицы
    styled = (
        coef_df.style
        .apply(style_coef, axis=1)
        .set_table_styles([
            {"selector": "thead th",
             "props": [("background-color", "#F3F4F6"),
                       ("color", "#111827"),
                       ("font-weight", "600"),
                       ("border-bottom", "2px solid #0D47A1")]},
            {"selector": "td",
             "props": [("border", "1px solid #d1d5db"),
                       ("color", "#111827"),
                       ("background-color", "#FFFFFF"),
                       ("font-size", "16px")]},
        ])
    )
    st.dataframe(styled, width="stretch", hide_index=True)
   
    st.markdown("### Метрики качества")
    st.markdown("""
    <style>
        div[data-testid="stMetric"] { 
            background-color: #FFFFFF !important;  /* Белый фон */
            border: 1px solid #d1d5db !important; 
            border-radius: 12px !important; 
            padding: 20px !important; 
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1) !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] { 
            color: #111827 !important; 
            font-weight: 700 !important;  /* Жирный заголовок */
            font-size: 0.95rem !important;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] { 
            color: #4B5563 !important;    /* Обычный текст значения */
            font-weight: 400 !important;  /* Не жирный */
            font-size: 1.8rem !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    from scipy import stats as sp_stats_m
    f_crit_m = float(sp_stats_m.f.ppf(0.95, int(ardl["k_vars"]), int(ardl["n_obs"]) - int(ardl["k_vars"]) - 1))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²",                  f"{ardl['rsquared']:.4f}")
    m2.metric("F-стат",              f"{ardl.get('f_stat', 0):.2f}")
    m3.metric("F-крит и p-значение", f"{f_crit_m:.2f} / {ardl.get('f_pval', 0):.4f}")
    m4.metric("MAE (ошибка)",        f"{ardl.get('mae', 0):.2f} п.п.")

    #   Ключевые показатели эффективности модели
    with st.expander("Ключевые показатели эффективности модели ARDL"):
        from scipy import stats as sp_stats_k
        r2 = ardl.get('rsquared', 0)
        f_stat = ardl.get('f_stat', 0)
        f_pval = ardl.get('f_pval', 0)
        aic = ardl.get('aic', 0)
        bic = ardl.get('bic', 0)
        mae = ardl.get('mae', 0)
        k_f = int(ardl.get('k_vars', 0))
        n_f = int(ardl.get('n_obs', 0))
        df2_f = n_f - k_f - 1
        f_crit = float(sp_stats_k.f.ppf(0.95, k_f, df2_f))
        f_ok = f_stat > f_crit
        scale = max(f_stat, f_crit) * 1.08
        w_stat = f_stat / scale * 100
        w_crit = f_crit / scale * 100
        bars = (
            '<div style="margin:6px 0 14px 0">'
            f'<div style="font-size:.9rem;color:#111827">F-стат (расчётное) = <b>{f_stat:.2f}</b></div>'
            '<div style="background:#E5E7EB;border-radius:6px;height:18px;margin-bottom:8px">'
            f'<div style="width:{w_stat:.1f}%;background:{"#2E7D32" if f_ok else "#C62828"};height:18px;border-radius:6px"></div></div>'
            f'<div style="font-size:.9rem;color:#111827">F-крит (α = 0.05; df₁ = {k_f}; df₂ = {df2_f}) = <b>{f_crit:.2f}</b></div>'
            '<div style="background:#E5E7EB;border-radius:6px;height:18px">'
            f'<div style="width:{w_crit:.1f}%;background:#0D47A1;height:18px;border-radius:6px"></div></div>'
            '</div>')
        verdict = (
            f"F-стат = {f_stat:.2f} &gt; F-крит = {f_crit:.2f}, поэтому гипотеза H₀ «все коэффициенты при регрессорах равны нулю» "
            f"отвергается на уровне 5 % (p = {f_pval:.4f}): модель в целом статистически значима, регрессия не случайна."
            if f_ok else
            f"F-стат = {f_stat:.2f} &lt; F-крит = {f_crit:.2f}: гипотеза H₀ не отвергается — модель в целом незначима.")
        st.markdown(
            '<div class="card">'
            f'<p><b>R² = {r2:.4f}</b>: модель объясняет <b>{r2*100:.2f}%</b> вариации темпа прироста импорта HS 16–22. '
            '</p>'
            f'<p><b>F-стат = {f_stat:.2f}; F-крит = {f_crit:.2f}</b>: тест Фишера проверяет H₀ о том, что все коэффициенты регрессии равны нулю. '
            f'Критическое значение берётся из распределения Фишера при α = 0.05 и числах степеней свободы df₁ = k = {k_f} (число регрессоров) '
            f'и df₂ = n − k − 1 = {n_f} − {k_f} − 1 = {df2_f}. {verdict}</p>'
            f'{bars}'
            f'<p><b>MAE = {mae:.2f} п.п.</b>: средняя абсолютная ошибка модели — в среднем модель ошибается на <b>{mae:.2f}</b> процентного пункта; '
            'темп прироста импорта по своей природе сильно волатилен.</p>'
            '</div>', unsafe_allow_html=True)

    st.markdown("### Проверка предпосылок МНК")
    lb, white_p, jb_p = diag.get("ljung_box", {}).get("p_value", 0), diag.get("white", {}).get("p_value", 0), diag.get("normality", {}).get("jb_p", 0)
    _sel = structure["table"][structure["table"]["spec"] == structure["spec"]].iloc[0]
    bg_p, bp_p, reset_p = float(_sel["BG_p"]), float(_sel["BP_p"]), float(_sel["RESET_p"])
    dw_val = float(np.sum(np.diff(resid.values) ** 2) / np.sum(resid.values ** 2))

    def _basis(p):
        return (f"p = {p:.4f} ≥ 0.05 → H₀ не отвергается, нарушений нет." if p >= 0.05
                else f"p = {p:.4f} < 0.05 → H₀ отвергается, предпосылка нарушена.")

    checks = [("Отсутствие автокорреляции", f"Ljung-Box: p = {lb:.4f}", lb >= 0.05,
               "Ошибки не зависят от предыдущих. " + _basis(lb)),
              ("Гомоскедастичность (Уайт)", f"White: p = {white_p:.4f}", white_p >= 0.05,
               "Дисперсия ошибок постоянна. " + _basis(white_p)),
              ("Нормальность (Жарка-Бера)", f"JB: p = {jb_p:.4f}", jb_p >= 0.05,
               "Остатки распределены нормально. " + _basis(jb_p))]
    cc = st.columns(2)
    for i, (lbl, test_str, ok, hint) in enumerate(checks):
        cur_icon = icon_ok if ok else icon_fail
        with cc[i % 2]:
            st.markdown(f"""
             <div class="card mnk-card">
                 <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                     <img src="data:image/png;base64,{cur_icon}" width="28" height="28" style="background:transparent;border:none;box-shadow:none;">
                     <span style="color:{'#2E7D32' if ok else '#C62828'}; font-weight:700; font-size:1rem;">{lbl}</span>
                 </div>
                 <span style="color:#111827">{test_str}</span> <br>
                 <span style="color:#4B5563;font-size:.85rem"> {hint}</span>
             </div>
             """, unsafe_allow_html=True)
    with st.expander("На чём основаны выводы"):
        explain_card([
            ("Общее правило", "в каждом тесте нулевая гипотеза H₀ — «предпосылка МНК выполняется». Уровень значимости 5 %: "
             "если p-значение ≥ 0.05, H₀ не отвергается (нарушений не обнаружено); если p &lt; 0.05 — предпосылка нарушена."),
            ("Автокорреляция (Льюнг–Бокс)", f"тест проверяет, не коррелирует ли остаток текущего года с остатком предыдущего года (лаг 1); "
             f"H₀ — корреляции нет. Дополнительно при отборе модели использован тест Бройша–Годфри (p = {bg_p:.4f}): "
             f"в моделях с лагом зависимой переменной он надёжнее статистики Дарбина–Уотсона (здесь DW = {dw_val:.2f}; значения около 2 означают отсутствие автокорреляции)."),
            ("Гомоскедастичность (Уайт)", f"квадраты остатков регрессируются на прогнозные значения модели и их квадраты; статистика LM = n·R² "
             f"сравнивается с χ²(2). H₀ — дисперсия ошибок постоянна. Дополнительно проверен тест Бройша–Пагана (p = {bp_p:.4f})."),
            ("Нормальность (Жарка–Бера)", "тест сравнивает асимметрию S и эксцесс K остатков с нормальными значениями 0 и 3: "
             "JB = n/6·(S² + (K−3)²/4), сравнивается с χ²(2). Нормальность нужна для корректных t- и F-тестов при малой выборке."),
            ("Спецификация (RESET)", f"тест Рамсея проверяет, не пропущена ли нелинейность; H₀ — форма модели линейна, p = {reset_p:.4f}."),
        ])

    st.markdown("---")
    st.caption("Тест выполнен для переменных модели: зависимой и отобранных непрерывных факторов. "
               "Фиктивные переменные не тестируются.")
    st.markdown("### ADF-тест на стационарность (уровни)")
    adf_rows = [{"Переменная": r["name"], "ADF-стат": f"{r['adf_statistic']:.4f}", "P-знач": f"{r['p_value']:.4f}", "Лагов": r["num_lags"], "Вывод": r["conclusion"]} for k, r in stat_results.items() if not k.startswith("Δ")]
    st.dataframe(pd.DataFrame(adf_rows), width="stretch", hide_index=True)

    st.markdown("### ADF — первые разности")
    diff_rows = [{"Переменная": r["name"], "ADF-стат": f"{r['adf_statistic']:.4f}", "P-знач": f"{r['p_value']:.4f}", "Вывод": "СТАЦИОНАРЕН" if r["is_stationary"] else "НЕСТАЦИОНАРЕН"} for k, r in stat_results.items() if k.startswith("Δ")]
    st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)
    
    st.markdown("---")

    # Графики остатков (Сетка 2x2 с заголовками и пояснениями)
    st.markdown("### Анализ остатков")

    from scipy import stats as sp_stats

    rv   = resid.values
    yrs  = [int(i) for i in resid.index]
    n_r  = len(rv)
    std_r = float(np.std(rv, ddof=1))
    imax = int(np.argmax(np.abs(rv)))
    worst_year, worst_val = yrs[imax], float(rv[imax])
    sign_changes = int(np.sum(np.sign(rv[1:]) != np.sign(rv[:-1])))
    skew_r = float(sp_stats.skew(rv))
    kurt_r = float(sp_stats.kurtosis(rv, fisher=False))
    out_years = [yrs[i] for i in range(n_r) if abs(rv[i]) > 2 * std_r]
    ok_lb, ok_wh, ok_jb = lb >= 0.05, white_p >= 0.05, jb_p >= 0.05
    worst_side = "завысила" if worst_val < 0 else "занизила"

    def _verdict(ok, yes, no):
        return yes if ok else no

    # Коррелограмма остатков
    from statsmodels.tsa.stattools import acf as _acf
    n_lag = max(1, min(8, n_r // 2))
    acf_vals = _acf(rv, nlags=n_lag, fft=False)[1:]
    acf_bound = 1.96 / np.sqrt(n_r)
    acf_max_i = int(np.argmax(np.abs(acf_vals)))
    acf_ok = bool(np.all(np.abs(acf_vals) < acf_bound))

    # РЯД 1
    col_r1_1, col_r1_2 = st.columns(2)
    with col_r1_1:
        st.markdown("**Остатки во времени**")
        fig_r1 = go.Figure()
        fig_r1.add_trace(go.Scatter(x=yrs, y=rv, mode="lines+markers",
                                    line=dict(color="#1565C0", width=2), marker=dict(color="#1565C0", size=5)))
        fig_r1.add_hline(y=0, line_dash="dash", line_color="#C62828")
        light_layout(fig_r1, 250)
        fig_r1.update_layout(showlegend=False)
        st.plotly_chart(fig_r1, width="stretch")
    with col_r1_2:
        st.markdown("**Распределение остатков**")
        fig_r2 = go.Figure()
        fig_r2.add_trace(go.Histogram(x=rv, nbinsx=10, marker_color="#2E7D32", opacity=0.75))
        light_layout(fig_r2, 250)
        fig_r2.update_layout(showlegend=False)
        st.plotly_chart(fig_r2, width="stretch")

    # РЯД 2
    col_r2_1, col_r2_2 = st.columns(2)
    with col_r2_1:
        st.markdown("**Коррелограмма остатков (ACF)**")
        fig_r5 = go.Figure()
        fig_r5.add_trace(go.Bar(x=list(range(1, n_lag + 1)), y=acf_vals, marker_color="#0D47A1"))
        fig_r5.add_hline(y=acf_bound, line_dash="dash", line_color="#C62828")
        fig_r5.add_hline(y=-acf_bound, line_dash="dash", line_color="#C62828")
        light_layout(fig_r5, 250)
        fig_r5.update_layout(showlegend=False, xaxis_title="Лаг", yaxis_title="Автокорреляция")
        fig_r5.update_yaxes(range=[-1, 1])
        fig_r5.update_xaxes(dtick=1)
        st.plotly_chart(fig_r5, width="stretch")
    with col_r2_2:
        st.markdown("**Разброс остатков**")
        fig_r4 = go.Figure()
        fig_r4.add_trace(go.Scatter(x=fitted.values, y=rv, mode="markers", marker=dict(color="#6A1B9A", size=6)))
        fig_r4.add_hline(y=0, line_dash="dash", line_color="#C62828")
        light_layout(fig_r4, 250)
        fig_r4.update_layout(showlegend=False, xaxis_title="Значение по модели, %", yaxis_title="Остаток, п.п.")
        st.plotly_chart(fig_r4, width="stretch")

    with st.expander("Пояснения к графикам остатков"):
        explain_card([
            ("Остатки во времени",
             f"остаток = факт − модель. Без автокорреляции остатки хаотично колеблются около нуля, без длинных серий одного знака. "
             f"Знак менялся {sign_changes} раз из {n_r - 1}; Льюнг–Бокс p = {lb:.3f}, Бройш–Годфри p = {bg_p:.3f} → "
             + _verdict(ok_lb and bg_p >= 0.05, "автокорреляции нет. ", "есть признаки автокорреляции. ")
             + f"Наибольшая ошибка — {worst_year} год ({worst_val:+.1f} п.п.)."),
            ("Коррелограмма",
             f"столбцы — автокорреляции остатков на лагах 1–{n_lag}, красные пунктирные линии — границы 95%-го доверительного интервала (±{acf_bound:.2f}). "
             f"Наибольшая по модулю автокорреляция {acf_vals[acf_max_i]:+.2f} на лаге {acf_max_i + 1}; "
             + (f"столбцы не выходят за границы, значимой автокорреляции нет, что согласуется с тестом Льюнга–Бокса (p = {lb:.3f}). "
                if acf_ok else "часть столбцов выходит за границы — есть признаки автокорреляции. ")),
            ("Распределение остатков",
             f"при нормальности гистограмма близка к симметричному «колоколу» около нуля. S = {skew_r:+.2f} (норма 0), "
             f"K = {kurt_r:.2f} (норма 3); Жарка–Бера p = {jb_p:.3f} → "
             + _verdict(ok_jb, "нормальность не отвергается.", "нормальность отвергается.")),
            ("Разброс остатков",
             f"остаток против значения модели: равномерная полоса около нуля — дисперсия постоянна, «воронка» — гетероскедастичность. "
             f"Уайт p = {white_p:.3f}, Бройш–Паган p = {bp_p:.3f} → "
             + _verdict(ok_wh and bp_p >= 0.05, "гетероскедастичность не обнаружена. ", "есть признаки гетероскедастичности. ")
             + (f"За пределами ±2σ: {', '.join(map(str, out_years))}." if out_years else "Остатков за пределами ±2σ нет.")),
        ])

    def draw_corr_heatmap(corr_df, caption):
        col_labels = list(corr_df.columns)
        z = corr_df.values

        annotations = []
        for i in range(len(col_labels)):
            for j in range(len(col_labels)):
                val = z[i, j]
                # Белый текст на тёмном фоне (|r| > 0.5), чёрный на светлом
                txt_color = "white" if abs(val) > 0.5 else "#111827"
                annotations.append(
                    dict(
                        x=col_labels[j],
                        y=col_labels[i],
                        text=f"{val:.2f}",
                        showarrow=False,
                        font=dict(color=txt_color, size=16, family="sans-serif"),
                        xref="x",
                        yref="y",
                    )
                )

        fig_c = go.Figure(data=go.Heatmap(
            z=z,
            x=col_labels,
            y=col_labels,
            colorscale="RdBu",
            zmid=0,
            zmin=-1, zmax=1,
            showscale=True,
            colorbar=dict(
                title=dict(text="r", font=dict(color=FONT_CLR)),
                tickfont=dict(color=FONT_CLR),
            ),
        ))

        fig_c.update_layout(annotations=annotations)
        light_layout(fig_c, 440)
        fig_c.update_xaxes(
            ticktext=col_labels, tickvals=col_labels,
            tickfont=dict(color=FONT_CLR, size=12),
            title_font=dict(color=FONT_CLR),
        )
        fig_c.update_yaxes(
            ticktext=col_labels, tickvals=col_labels,
            tickfont=dict(color=FONT_CLR, size=12),
            title_font=dict(color=FONT_CLR),
        )
        st.plotly_chart(fig_c, width="stretch")
        st.markdown(f'<div class="muted" style="font-size:.85rem">{caption}</div>',
                    unsafe_allow_html=True)

    st.markdown("### Корреляционная матрица (по рядам, которые идут в модель)")
    draw_corr_heatmap(
        corr_matrices["model"],
        "Отбор факторов выполнен по этой матрице. FAO взят в темпах прироста, %.",
    )

    st.markdown("### Мультиколлинеарность (VIF)")
    st.caption("VIF рассчитан для регрессоров итогового уравнения.")
    vif_tbl = [{"Переменная": _disp(r["variable"]), "VIF": f"{r['VIF']:.4f}", "Статус": " Высокая" if r["VIF"] > 10 else "Норма"} for _, r in vif_results.iterrows()]
    st.dataframe(pd.DataFrame(vif_tbl), width="stretch", hide_index=True)
    vif_max_all = float(vif_results["VIF"].max())
    with st.expander("Пояснение к мультиколлинеарности"):
        explain_card([
            ("Что это", "сильная линейная связь между объясняющими переменными: оценки коэффициентов становятся неустойчивыми, а их ошибки — завышенными."),
            ("VIF", "VIF = 1 / (1 − R²ⱼ), где R²ⱼ — детерминация регрессии j-й переменной на остальные. "
                    "VIF &lt; 5 — связи практически нет; 5–10 — умеренная; &gt; 10 — высокая."),
            ("Вывод", f"максимальный VIF среди регрессоров итогового уравнения = {vif_max_all:.2f}. "
                      + ("Мультиколлинеарность не обнаружена." if vif_max_all < 5 else
                         "Умеренная мультиколлинеарность." if vif_max_all <= 10 else "Высокая мультиколлинеарность.")),
            ("Отбор факторов", f"связь между кандидатами в факторы контролировалась ещё на этапе корреляционной матрицы (порог |r| = {R_COLLINEAR:.2f})."),
        ])
    st.markdown("---")
    n_sig = sum(1 for v, p in pvalues.items() if v != "const" and p < 0.10)
    n_terms = sum(1 for v in params if v != "const")
    diag_ok = lb >= 0.05 and white_p >= 0.05 and jb_p >= 0.05
    if n_sig == n_terms:
        sig_text = f"Все {n_terms} слагаемых модели статистически значимы (p &lt; 0.10)."
    else:
        sig_text = (f"Значимы {n_sig} из {n_terms} слагаемых модели (p &lt; 0.10); "
                    f"остальные отобраны корреляционным отбором, но в регрессии их "
                    f"статистическая значимость не подтверждается.")
    if diag_ok:
        diag_text = ("Диагностика остатков: автокорреляция не обнаружена, "
                     "гомоскедастичность не нарушена, нормальность не отвергается.")
    else:
        diag_text = ("Диагностика остатков: выявлены отклонения — "
                     "проверьте предпосылки МНК в таблице выше.")
    st.markdown(f"""<div class="card">
         <b>Итоговое резюме</b> <br><br>
         <span style="color:#111827">
        Модель ARDL успешно построена: зависимая переменная — темп прироста импорта продукции, п.п.,
        независимые факторы отобраны по корреляционной матрице
        (<b>{", ".join(screen["selected"])}</b>); в итоговую модель вошли только значимые:
        <b>{", ".join(independents + extras)}</b>
        (лаги: {", ".join(_disp(v) for v in params if v != "const")}). {sig_text}
        R² = <b>{ardl['rsquared']:.4f}</b>, MAE = <b>{ardl.get('mae', 0):.2f} п.п.</b>. <br>
        {diag_text}
         </span> </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Исходные данные")
    raw = df[["IMP", "GDP", "FAO", "REER_IPC", "REER_PPI"]].copy()
    if "FAO_LVL" in df_levels.columns:
        raw["FAO_LVL"] = df_levels["FAO_LVL"]
    raw_labels = {
        "IMP": "Импорт HS 16–22, темп прироста, %",
        "GDP": "ВВП, темп прироста, %",
        "FAO": "Индекс цен FAO, темп прироста, %",
        "FAO_LVL": "Индекс цен FAO, уровень (2014–2016 = 100)",
        "REER_IPC": "РЭК по ИПЦ, изменение за год, %",
        "REER_PPI": "РЭК по ИЦП, изменение за год, %",
    }
    raw = raw[[c for c in raw_labels if c in raw.columns]]
    chosen = st.multiselect(
        "Показатели на графике", options=list(raw.columns), default=["IMP", "GDP"],
        format_func=lambda c: raw_labels[c], key="raw_series")
    gc1, gc2 = st.columns(2)
    with gc1:
        scale_mode = st.radio("Шкала", ["Исходные значения", "Стандартизованные (z-оценки)"],
                              horizontal=True, key="raw_scale")
    with gc2:
        show_crisis = st.checkbox("Выделить кризисные годы", value=True, key="raw_crisis")
    if not chosen:
        st.info("Выберите хотя бы один показатель.")
    else:
        palette = ["#0D47A1", "#2E7D32", "#E65100", "#6A1B9A", "#C62828", "#00838F"]
        fig_raw = go.Figure()
        for i, c in enumerate(chosen):
            s_ = raw[c]
            y_ = (s_ - s_.mean()) / s_.std(ddof=1) if scale_mode.startswith("Станд") else s_
            fig_raw.add_trace(go.Scatter(
                x=[int(v) for v in raw.index], y=y_, mode="lines+markers", name=raw_labels[c],
                line=dict(color=palette[i % len(palette)], width=2.5), marker=dict(size=6)))
        if show_crisis and "D_krizis" in df.columns:
            for yr in df.index[df["D_krizis"] == 1]:
                fig_raw.add_vrect(x0=int(yr) - 0.5, x1=int(yr) + 0.5, fillcolor="#C62828",
                                  opacity=0.12, line_width=0)
        fig_raw.add_hline(y=0, line_color="#9CA3AF", line_width=1)
        fig_raw.update_xaxes(dtick=1, tickangle=-90, title_text="Год")
        fig_raw.update_yaxes(title_text="z-оценка" if scale_mode.startswith("Станд") else "Значение")
        light_layout(fig_raw, 480)
        fig_raw.update_layout(legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_raw, width="stretch")
        with st.expander("Таблица значений"):
            tbl_raw = raw[chosen].rename(columns=raw_labels).round(2)
            tbl_raw.index = [int(v) for v in tbl_raw.index]
            tbl_raw.index.name = "Год"
            st.dataframe(tbl_raw, width="stretch")