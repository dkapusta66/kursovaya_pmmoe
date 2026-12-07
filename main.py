"""
Эконометрическое моделирование зависимости темпа прироста импорта HS 16–22
от внешнеэкономических факторов (Республика Беларусь).

Логика модели:
  * ЗАВИСИМАЯ переменная  — темп прироста импорта HS 16–22, % (второй столбец файла).
  * НЕЗАВИСИМЫЕ факторы  — отбираются по корреляционной матрице:
      1) фактор должен быть связан с зависимой переменной (|r| >= R_THRESHOLD);
      2) связь фактора с зависимой переменной должна быть СИЛЬНЕЕ его связи
         с любым другим фактором-кандидатом — тогда отобранные факторы
         взаимно «независимы» (нет мультиколлинеарности);
      3) из прошедших отбор факторов оставляется не более MAX_FACTORS
         (выборка мала: 2002–2021, n = 20);
      4) фиктивная переменная кризисных лет (D_krizis) проходит тот же отбор
         и входит в модель как контрольная переменная (без лагов).
  * Модель — ARDL с пошаговым отбором лагов (backward elimination);
    последний оставшийся лаг каждого отобранного фактора из модели не удаляется.
"""

import re
import warnings

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple

import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from scipy.stats import chi2, t as t_dist

warnings.filterwarnings("ignore", category=FutureWarning)


# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ

# Зависимая переменная и правила сопоставления колонок исходного Excel
# с внутренними именами модели (поиск ключевых слов без учёта регистра).
DEPENDENT = "IMP"

COLUMN_RULES = [
    (DEPENDENT,  ("импорт", "import")),
    ("GDP",       ("ввп", "gdp")),
    ("FAO_LVL",   ("fao", "продовольств")),
    ("REER_IPC",  ("ипц",)),
    ("REER_PPI",  ("ицп",)),
]

# Фиктивные переменные кризисных лет (D_krizis) переносятся как есть.
DUMMY_PATTERN = re.compile(r"d_\w+")

# Кандидаты в независимые факторы и контрольные фиктивные переменные
FACTORS = ["GDP", "FAO", "REER_IPC", "REER_PPI"]
EXTRAS = ["D_krizis"]

# Пороги корреляционного отбора
R_THRESHOLD = 0.30    # минимальная |r| связи фактора с зависимой переменной
R_COLLINEAR = 0.80    # порог мультиколлинеарности между независимыми факторами
MAX_FACTORS = 2       # не более двух факторов: выборка мала (n = 20, 2002–2021)

# ОПЦИЯ: добавить фиктивную переменную для 2008 г. (мировой финансовый кризис).
# В исходных данных D_krizis = 1 только для 2009, 2011, 2015 и 2020 гг., а пик
# импорта (+35,1 % в 2008 г.) приходится на ещё один кризисный год. Если
# переключить флаг в True, в модель добавится D_2008 и она лучше объясняет
# кризисную динамику (R² 0,63 -> 0,70, MAE 7,2 -> 6,4 п.п.).
ADD_CRISIS_2008 = False

# Импульсные контрольные переменные: 1 в указанный год, иначе 0. Они не являются
# экономическими факторами, а «забирают» один аномальный год (2009 — мировой
# финансовый кризис: импорт −23,8 %, остаток модели −21,7 п.п.) и всегда
# остаются в модели. В прогнозе равны нулю.
IMPULSE_CONTROLS = {"I2009": 2009}
REQUIRE_LAG0 = True   # ВВП текущего года обязателен: модели без ВВП(t) не имеют экономического смысла


def get_permanent_controls(df):
    """Контрольные переменные, которые всегда входят в модель."""
    ctrl = [c for c in IMPULSE_CONTROLS if c in df.columns]
    if "D_2008" in df.columns:
        ctrl.append("D_2008")
    return ctrl


def load_and_prepare_data(filepath: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Загружает данные из Excel, приводит колонки к стандартным именам,
    устраняет дубликаты и пропуски.

    Возвращает два фрейма:
      df        — ряды для модели (FAO — в темпах прироста, %);
      df_levels — те же данные в уровнях (FAO_LVL — индекс 2014–2016=100),
                  на них строится корреляционная матрица «как в Excel».
    """
    print("." * 70)
    print("ШАГ 1: Загрузка и подготовка данных")
    print("." * 70)

    df = pd.read_excel(filepath)
    print(f"\nЗагружено {len(df)} наблюдений.")
    print(f"Исходные колонки: {list(df.columns)}")

    # --- поиск колонки с периодом (до переименования) ---
    period_col = None
    for col in df.columns:
        if col.lower().strip() in ("date", "year", "дата", "год", "период"):
            period_col = col
            break

    # --- сопоставление колонок ---
    column_mapping = {}
    for col in df.columns:
        cl = col.lower().strip()
        for target, keys in COLUMN_RULES:
            if any(k in cl for k in keys):
                column_mapping[col] = target
                break
        else:
            if DUMMY_PATTERN.fullmatch(cl):
                column_mapping[col] = col.strip()

    if column_mapping:
        df = df.rename(columns=column_mapping)
        print(f"Сопоставление колонок: {column_mapping}")

    # --- служебные колонки (isReported, isAggregate, Версия HS и пр.) в модель не идут ---
    service_cols = [c for c in df.columns
                     if c not in set(column_mapping.values()) and c != period_col]
    if service_cols:
        print(f"Исключены служебные колонки: {service_cols}")
        df = df.drop(columns=service_cols)

    # Обязательные колонки
    if DEPENDENT not in df.columns:
        raise ValueError(f"Нет обязательной колонки: {DEPENDENT}")

    # Приведение к числовому типу
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(',', '.')
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna()
    print(f"После очистки: {len(df)} наблюдений.")

    # Опциональная фиктивная переменная для кризисного 2008 года
    if ADD_CRISIS_2008 and period_col is not None and period_col in df.columns:
        years = pd.to_numeric(df[period_col], errors="coerce")
        df["D_2008"] = (years == 2008).astype(int)
        print("  Добавлена фиктивная переменная D_2008 (мировой финансовый кризис 2008 г.)")

    # Импульсные контрольные переменные (аномальные годы)
    if period_col is not None and period_col in df.columns:
        years_ = pd.to_numeric(df[period_col], errors="coerce")
        for name_, yr_ in IMPULSE_CONTROLS.items():
            df[name_] = (years_ == yr_).astype(int)
            print(f"  Добавлена импульсная переменная {name_} (1 в {yr_} г.)")

    # Дата как индекс
    if period_col is not None and period_col in df.columns:
        df = df.set_index(period_col)
        df.index.name = "Period"
        print(f"Временной индекс: {df.index.name}")

    # --- производные ряды ---
    # Индекс FAO задан в уровнях (2014–2016=100), а зависимая переменная и
    # остальные факторы — в темпах прироста, %. Для сопоставимости FAO также
    # переводится в темп прироста: в уровнях индекс имеет сильный общий тренд
    # (53 → 126) и даёт ложную «сильную» связь с темпами роста.
    # Уровневая копия (FAO_LVL) сохраняется в df_levels — по ней строится
    # корреляционная матрица «по уровням», ровно как её даёт Excel (=КОРРЕЛ()).
    if "FAO_LVL" in df.columns:
        df["FAO"] = df["FAO_LVL"].pct_change() * 100

    df_levels = df.copy()       # уровни (FAO_LVL) — для сравнения с Excel
    keep = [c for c in [DEPENDENT, "GDP", "REER_IPC", "REER_PPI", "D_krizis"] if c in df.columns]
    df = df.dropna(subset=keep)
    print(f"Итоговая выборка: {len(df)} наблюдений ({df.index.min()}–{df.index.max()}).")
    print("  (в модели FAO — темп прироста; уровень FAO_LVL остаётся только для сравнительной матрицы)")
    print(f"Зависимая переменная: {DEPENDENT} (темп прироста импорта HS 16–22, %)")

    print(f"\nОписательная статистика:")
    print(df.describe())

    return df, df_levels


# 2. КОРРЕЛЯЦИОННЫЕ МАТРИЦЫ: ПО УРОВНЯМ (EXCEL) И ПО РЯДАМ МОДЕЛИ

def build_correlation_matrices(df: pd.DataFrame, df_levels: pd.DataFrame) -> dict:
    """
    Строит две корреляционные матрицы (коэффициент Пирсона):

    1) "model"  — по рядам, которые реально входят в модель:
       IMP, GDP, FAO (темп прироста, %), REER_IPC, REER_PPI, D_krizis.
       Отбор факторов выполняется именно по этой матрице.
    2) "levels" — по уровням (FAO Food Price Index в уровне, n = 20).
       Это ровно та матрица, которую даёт Excel (=КОРРЕЛ() по исходным данным).

    Расхождение между ними и есть причина расхождения Excel и кода.
    """
    model_cols = [c for c in [DEPENDENT, "GDP", "FAO", "REER_IPC", "REER_PPI"] if c in df.columns]
    model_cols += [c for c in df.columns if DUMMY_PATTERN.fullmatch(str(c).lower().strip())]
    corr_model = df[model_cols].corr()

    lvl_cols = [c for c in [DEPENDENT, "GDP", "FAO_LVL", "REER_IPC", "REER_PPI"] if c in df_levels.columns]
    lvl_cols += [c for c in df_levels.columns if DUMMY_PATTERN.fullmatch(str(c).lower().strip())]
    corr_levels = df_levels[lvl_cols].corr()

    print("\nКорреляционная матрица ПО УРОВНЯМ (как в Excel, n = %d):" % len(df_levels))
    print(corr_levels.round(4).to_string())
    print("\nКорреляционная матрица ПО РЯДАМ МОДЕЛИ (n = %d, FAO — темп прироста, %%):" % len(df))
    print(corr_model.round(4).to_string())
    if "FAO_LVL" in corr_levels.columns and "FAO" in corr_model.columns:
        print("\n  → FAO в матрице «по уровням» — это индекс с трендом (53 → 126):")
        print("    r(FAO_уровень, IMP) = %+.3f, а r(FAO_темп, IMP) = %+.3f."
              % (corr_levels.loc[DEPENDENT, "FAO_LVL"], corr_model.loc[DEPENDENT, "FAO"]))
        print("    Поэтому матрица «по уровням» не годится для отбора факторов модели.")

    return {"model": corr_model, "levels": corr_levels}


# 3. ОТБОР НЕЗАВИСИМЫХ ФАКТОРОВ ПО КОРРЕЛЯЦИОННОЙ МАТРИЦЕ

def screen_factors_by_correlation(
    df: pd.DataFrame,
    dependent: str = DEPENDENT,
    candidates: List[str] = None,
    controls: List[str] = None,
    r_threshold: float = R_THRESHOLD,
    r_collinear: float = R_COLLINEAR,
    max_factors: int = MAX_FACTORS,
    corr: pd.DataFrame = None,
) -> dict:
    """
    Отбор независимых факторов по корреляционной матрице.

    Шаг 1. Связь фактора с зависимой переменной: |r| >= r_threshold.
    Шаг 2. Связь фактора с зависимой переменной должна быть СИЛЬНЕЕ его связи
            с любым другим фактором-кандидатом:
            |r(фактор, зависимая)| > max |r(фактор, прочие)|.
            Именно это означает, что выбранные факторы взаимно независимы:
            каждый из них «принадлежит» зависимой переменной, а не другому фактору.
    Шаг 3. Из прошедших отбор факторов оставляем не более max_factors
            (выборка мала: 2002–2021, n = 20) — самые связанные с зависимой.
    Шаг 4. Проверка мультиколлинеарности между ОТОБРАННЫМИ факторами:
            |r| < r_collinear, иначе остаётся более сильный фактор.
    """
    candidates = [c for c in (candidates or FACTORS) if c in df.columns]
    controls = [c for c in (controls or []) if c in df.columns]
    pool = candidates + [c for c in controls if c not in candidates]

    print("\n" + "." * 70)
    print("ШАГ 2: Отбор независимых факторов по корреляционной матрице")
    print("." * 70)

    cols = [dependent] + pool
    corr = df[cols].corr() if corr is None else corr
    n = len(df)

    rows = []
    for c in pool:
        r = float(corr.loc[dependent, c])
        n_used = int(df[[dependent, c]].dropna().shape[0])
        if abs(r) < 1 and n_used > 2:
            t_stat = r * np.sqrt((n_used - 2) / (1 - r ** 2))
            p_val = float(2 * (1 - t_dist.cdf(abs(t_stat), n_used - 2)))
        else:
            t_stat, p_val = np.inf, 0.0
        others = {o: float(corr.loc[c, o]) for o in pool if o != c}
        max_abs = max((abs(v) for v in others.values()), default=0.0)
        rows.append({
            "factor": c,
            "r_dependent": r,
            "p_value": p_val,
            "n_obs": n_used,
            "max_abs_r_others": max_abs,
            "max_abs_r_partner": max(others, key=lambda k: abs(others[k])) if others else "",
        })

    # --- Шаг 1: связь с зависимой; Шаг 2: связь сильнее, чем с прочими ---
    for row in rows:
        row["passes_link"] = abs(row["r_dependent"]) >= r_threshold
        row["passes_dominance"] = abs(row["r_dependent"]) > row["max_abs_r_others"]

    qualified = [row for row in rows if row["passes_link"] and row["passes_dominance"]]
    qualified.sort(key=lambda row: abs(row["r_dependent"]), reverse=True)

    # --- Шаг 3: не более max_factors факторов ---
    selected = [row["factor"] for row in qualified[:max_factors]]

    for row in rows:
        if not row["passes_link"]:
            row["reason"] = "исключён: |r| с зависимой < %.2f" % r_threshold
        elif not row["passes_dominance"]:
            row["reason"] = ("исключён: сильнее связан с %s (|r|=%.3f), чем с зависимой (|r|=%.3f)"
                             % (row["max_abs_r_partner"], row["max_abs_r_others"],
                                abs(row["r_dependent"])))
        elif row["factor"] in selected:
            row["reason"] = ("включён: |r| с зависимой = %.3f > max|r| с прочими = %.3f"
                             % (abs(row["r_dependent"]), row["max_abs_r_others"]))
        else:
            row["reason"] = "не вошёл в топ-%d (ограничение по малой выборке)" % max_factors

    # --- Шаг 4: мультиколлинеарность между ОТОБРАННЫМИ факторами ---
    dropped = []
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            f1, f2 = selected[i], selected[j]
            r12 = float(corr.loc[f1, f2])
            if abs(r12) >= r_collinear:
                r1 = float(corr.loc[dependent, f1])
                r2 = float(corr.loc[dependent, f2])
                weak, strong = (f1, f2) if abs(r1) < abs(r2) else (f2, f1)
                print(f"  Мультиколлинеарность: {f1} ↔ {f2} (r={r12:+.3f}) → исключаем {weak}")
                selected.remove(weak)
                dropped.append(weak)
                for row in rows:
                    if row["factor"] == weak:
                        row["reason"] = f"исключён: мультиколлинеарность с {strong} (r={r12:+.3f})"

    print("\n  Корреляция кандидатов с зависимой переменной и с прочими факторами:")
    print(f"  {'фактор':<12}{'r(зависимая)':>14}{'p':>9}{'max|r(прочие)|':>16}  решение")
    for row in rows:
        print(f"  {row['factor']:<12}{row['r_dependent']:>+14.3f}{row['p_value']:>9.4f}"
              f"{row['max_abs_r_others']:>16.3f}  {row['reason']}")

    print("\n  Отобранные факторы (не более %d):" % max_factors, selected)
    dummies = [f for f in selected if DUMMY_PATTERN.fullmatch(str(f).lower().strip())]
    if dummies:
        print("  из них фиктивные (контрольные переменные, без лагов):", dummies)

    return {
        "corr": corr,
        "table": rows,
        "selected": selected,
        "dropped": dropped,
        "controls": controls,
        "r_threshold": r_threshold,
        "r_collinear": r_collinear,
        "max_factors": max_factors,
    }


# 3. ADF-ТЕСТ НА СТАЦИОНАРНОСТЬ

def adf_test(series: pd.Series, name: str) -> dict:
    # Расширенный тест Дики-Фуллера (ADF).
    s = pd.Series(series.values.ravel(), name=name)
    result = adfuller(s.dropna(), maxlag=None, autolag="AIC", regression="c")
    return {
        "name": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "num_lags": result[2],
        "critical_values": result[4],
        "is_stationary": result[1] < 0.05,
        "conclusion": "СТАЦИОНАРЕН" if result[1] < 0.05 else "НЕСТАЦИОНАРЕН",
    }


def test_all_stationarity(df: pd.DataFrame, columns=None) -> Dict[str, dict]:
    # ADF-тест для всех числовых переменных (уровень и первые разности).
    # Фиктивные переменные из теста исключаются: ADF для них не несёт
    # экономического смысла.
    print("\n" + "." * 70)
    print("ШАГ 3: Тесты на стационарность (ADF)")
    print("." * 70)

    results = {}
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if not DUMMY_PATTERN.fullmatch(str(c).lower().strip())
                and c not in IMPULSE_CONTROLS]
    if columns is not None:     # только переменные, участвующие в модели
        num_cols = [c for c in num_cols if c in columns]

    # Уровень
    print("\n Тест на уровне (levels) ")
    for col in num_cols:
        res = adf_test(df[col], col)
        results[col] = res
        print(f"  {col:>15}: ADF={res['adf_statistic']:.4f}, p={res['p_value']:.4f} → {res['conclusion']}")

    # Первые разности
    print("\n Тест на первых разностях (Δ) ")
    for col in num_cols:
        diff = df[col].diff().dropna()
        res = adf_test(diff, f"Δ{col}")
        results[f"Δ{col}"] = res
        status = "СТАЦИОНАРЕН (I(1))" if res["is_stationary"] else "НЕСТАЦИОНАРЕН"
        print(f"  {f'Δ{col}':>15}: ADF={res['adf_statistic']:.4f}, p={res['p_value']:.4f} → {status}")

    return results


# 4. АНАЛИЗ КОРРЕЛЯЦИЙ

def model_vif(ardl_result: dict) -> pd.DataFrame:
    """VIF регрессоров ИТОГОВОГО уравнения (без константы)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    print("\n" + "." * 70)
    print("Проверка мультиколлинеарности (VIF) — регрессоры итоговой модели")
    print("." * 70)
    model = ardl_result["model"]
    exog = np.asarray(model.model.exog, dtype=float)
    names = list(model.model.exog_names)
    rows = []
    for i_, nm in enumerate(names):
        if nm == "const":
            continue
        rows.append({"variable": nm.replace("y_L", DEPENDENT + "_L"),
                     "VIF": float(variance_inflation_factor(exog, i_))})
    vif_data = pd.DataFrame(rows)
    for _, row in vif_data.iterrows():
        status = "Высокая" if row["VIF"] > 10 else "Норма"
        print(f"  {row['variable']:>15}: {row['VIF']:.4f} → {status}")
    return vif_data


# 5. ARDL С ПОШАГОВЫМ ОТБОРОМ ЛАГОВ ДЛЯ КАЖДОГО ФАКТОРА

def build_lagged_dataset(
    y: pd.Series,
    X_vars: Dict[str, pd.Series],
    ar_lags: List[int],
    dl_lags: Dict[str, List[int]],
) -> Tuple[pd.Series, pd.DataFrame]:

    data = pd.DataFrame(index=y.index)

    for lag in ar_lags:
        data[f"y_L{lag}"] = y.shift(lag)

    for var_name, lags in dl_lags.items():
        x = X_vars[var_name]
        for lag in lags:
            data[f"{var_name}_L{lag}"] = x.shift(lag)

    data = sm.add_constant(data)

    combined = pd.concat([y.rename("y"), data], axis=1).dropna()
    return combined["y"], combined.drop(columns=["y"])


def backward_elimination(
    y_clean: pd.Series,
    X_clean: pd.DataFrame,
    significance_level: float = 0.05,
    drop_const: bool = False,
    protected: Optional[List[str]] = None,
    factor_groups: Optional[List[List[str]]] = None,
) -> Tuple[object, list]:
    """
    Backward elimination: пошагово удаляем наименее значимый регрессор
    (кроме константы и защищённых переменных), пока все оставшиеся не станут значимыми.

    factor_groups — группы лагов каждого фактора. Последний оставшийся лаг
    фактора из удаления защищён: фактор, отобранный по корреляционной матрице,
    должен остаться в итоговой модели.
    """
    protected = set(protected or [])
    groups = [set(g) for g in (factor_groups or [])]
    current_X = X_clean.copy()
    excluded = []

    while True:
        model = sm.OLS(y_clean, current_X).fit()
        pvalues = model.pvalues.drop("const", errors="ignore")
        pvalues = pvalues[[p for p in pvalues.index if p not in protected]]

        if len(pvalues) == 0:
            break

        # последний лаг каждого фактора не удаляем
        last_lags = set()
        for g in groups:
            present = [v for v in pvalues.index if v in g]
            if len(present) == 1:
                last_lags.add(present[0])

        candidates = (pvalues.drop(index=list(last_lags))
                      if len(last_lags) < len(pvalues) else pvalues)

        max_pval = candidates.max()
        if max_pval <= significance_level:
            break  # Все значимы

        worst_var = candidates.idxmax()
        excluded.append(worst_var)
        current_X = current_X.drop(columns=[worst_var])

    model = sm.OLS(y_clean, current_X).fit()

    return model, excluded


# -*- coding: utf-8 -*-
# =====================  ARDL: выбор структуры, оценка, прогноз  =====================

# Параметры выбора структуры ARDL
SIG_LEVEL = 0.10      # все коэффициенты (кроме константы) должны быть значимы на 10 %
DIAG_LEVEL = 0.05     # тесты предпосылок МНК: H0 (нет проблемы) не должна отвергаться при p < 0.05
VIF_MAX = 5.0         # допустимая мультиколлинеарность
MAX_AR_LAG = 3        # лаги импорта: любые подмножества из {1, 2, 3} (или ни одного)
MAX_DL_LAG = 3        # лаги ВВП: любые непустые подмножества из {0, 1, 2, 3}
MAX_DUMMY_LAG = 3     # лаги кризисной переменной: любые непустые подмножества из {0, 1, 2, 3}
ALL_LAG_SUBSETS = True  # True — проверяются ВСЕ комбинации лагов (не только подряд идущие)
MAX_REGRESSORS = 3    # n ≈ 20: не более 3 регрессоров (≥ 6 наблюдений на параметр), иначе переобучение
REQUIRE_LAGS = True   # True — отбрасывать статические модели (в модели должен быть хотя бы один лаг)
REQUIRE_CRISIS = True # кризисная переменная D_krizis обязана остаться в модели (тема работы)
# допустимые наборы лагов фиктивной переменной при ALL_LAG_SUBSETS = False
DUMMY_LAG_SETS = [(0,), (1,), (0, 1)]


def _lag_tuple(v):
    """q (число) -> лаги 0..q; кортеж -> как есть."""
    return tuple(range(v + 1)) if isinstance(v, (int, np.integer)) else tuple(v)


def _ar_lags(p):
    """p (число) -> лаги 1..p; кортеж -> как есть."""
    return tuple(range(1, p + 1)) if isinstance(p, (int, np.integer)) else tuple(p)


def _fmt_lags(v):
    return ",".join(map(str, _lag_tuple(v)))


def _dummy_name(e, l):
    return e if l == 0 else f"{e}_L{l}"


def _ardl_columns(independents, extras, p, q_map, e_map=None):
    """Регрессоры ARDL. q_map: {фактор: None | q}; e_map: {фиктивная: None | (лаги)}."""
    e_map = e_map if e_map is not None else {e: (0,) for e in extras}
    cols = [f"y_L{l}" for l in _ar_lags(p)]
    for f in independents:
        if q_map.get(f) is not None:
            cols += [f"{f}_L{l}" for l in _lag_tuple(q_map[f])]
    for e in extras:
        if e_map.get(e) is not None:
            cols += [_dummy_name(e, l) for l in _lag_tuple(e_map[e])]
    return cols


def _build_regressors(df, dependent, independents, extras, p, q_map, e_map=None):
    e_map = e_map if e_map is not None else {e: (0,) for e in extras}
    data = {}
    for l in _ar_lags(p):
        data[f"y_L{l}"] = df[dependent].shift(l)
    for f in independents:
        if q_map.get(f) is not None:
            for l in _lag_tuple(q_map[f]):
                data[f"{f}_L{l}"] = df[f].shift(l)
    for e in extras:
        if e_map.get(e) is not None:
            for l in _lag_tuple(e_map[e]):
                data[_dummy_name(e, l)] = df[e].shift(l)
    return pd.DataFrame(data, index=df.index)


def _ardl_frame(df, dependent, independents, extras, p, q_map, e_map=None):
    """Матрица регрессоров и зависимая переменная для спецификации ARDL."""
    X = _build_regressors(df, dependent, independents, extras, p, q_map, e_map)
    frame = pd.concat([df[dependent].rename("y"), X], axis=1).dropna()
    return frame["y"], frame.drop(columns=["y"])


def robust_pvalues(X, resid, beta, cov_type="HC3"):
    """
    Робастные (HC3) стандартные ошибки и p-значения.

    При n = 20 и кризисных выбросах классические t-тесты могут завышать
    значимость, поэтому HC3-оценки приводятся как проверка устойчивости.
    """
    X = np.asarray(X, dtype=float)
    resid = np.asarray(resid, dtype=float)
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    H = np.einsum("ij,jk,ik->i", X, XtXi, X)
    omega = (resid / np.clip(1.0 - H, 0.05, None)) ** 2
    meat = X.T @ (X * omega[:, None])
    V = XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(V))
    t = beta / se
    p = 2 * (1 - t_dist.cdf(np.abs(t), max(n - k, 1)))
    return se, p


def _ols_assumptions(m):
    """Тесты предпосылок МНК для подогнанной OLS-модели statsmodels."""
    from statsmodels.stats.diagnostic import (acorr_breusch_godfrey, het_breuschpagan,
                                              het_white, linear_reset)
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    resid = np.asarray(m.resid, dtype=float)
    exog = m.model.exog
    out = {}
    try:
        out["BG_p"] = float(acorr_breusch_godfrey(m, nlags=1)[1])    # автокорреляция
    except Exception:
        out["BG_p"] = np.nan
    try:
        out["BP_p"] = float(het_breuschpagan(resid, exog)[1])        # гетероскедастичность
    except Exception:
        out["BP_p"] = np.nan
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            wp = float(het_white(resid, exog)[1])
        # вырожденная вспомогательная регрессия (дубли столбцов) — тест неинформативен
        out["White_p"] = np.nan if any("rank-deficient" in str(x.message) for x in w) else wp
    except Exception:
        out["White_p"] = np.nan
    out["JB_p"] = float(jarque_bera(resid)[1])                        # нормальность
    try:
        out["RESET_p"] = float(linear_reset(m, power=2, use_f=True).pvalue)   # спецификация
    except Exception:
        out["RESET_p"] = np.nan
    out["DW"] = float(((np.diff(resid)) ** 2).sum() / (resid @ resid))
    if exog.shape[1] > 2:
        out["VIF_max"] = float(max(variance_inflation_factor(exog, i) for i in range(1, exog.shape[1])))
    else:
        out["VIF_max"] = 1.0
    return out


def _search_specs(df, dependent, independents, extras, max_ar_lag, max_dl_lag,
                  max_regressors, require_crisis, sig_level, diag_level, vif_max,
                  all_subsets=ALL_LAG_SUBSETS, max_dummy_lag=MAX_DUMMY_LAG, full_diag=False,
                  controls=(), require_lag0=REQUIRE_LAG0):
    """
    Перебор ВСЕХ спецификаций ARDL для заданного пула факторов (включая статические
    и «тяжёлые» с большим числом лагов). Ограничение на число регрессоров здесь
    не применяется: оно учитывается только при выборе итоговой модели (колонка k_ok).
    Тесты предпосылок МНК считаются для моделей со значимыми коэффициентами
    (или для всех, если full_diag=True — например, для выгрузки в Excel).
    """
    import itertools

    def subsets(max_lag):
        # ВСЕ непустые подмножества лагов {0..max_lag}: (0,), (1,), (0,1), (0,2), (1,3), ...
        return [c for k in range(1, max_lag + 1 + 1)
                for c in itertools.combinations(range(max_lag + 1), k)]

    if all_subsets:
        # фактор из модели НЕ исключается: в каждом факторе хотя бы один лаг
        q_options = subsets(max_dl_lag)
        e_options = subsets(max_dummy_lag) + ([] if require_crisis else [None])
    else:
        q_options = [None] + list(range(0, max_dl_lag + 1))
        e_options = list(DUMMY_LAG_SETS) + ([] if require_crisis else [None])
    rows = []
    # лаги зависимой переменной: без них или любое непустое подмножество из {1..max_ar_lag}
    ar_options = [()] + [c for k in range(1, max_ar_lag + 1)
                         for c in itertools.combinations(range(1, max_ar_lag + 1), k)]
    for p in ar_options:
        for q_tuple in itertools.product(*[q_options] * len(independents)):
            # контрольные переменные всегда в модели с лагом 0, лаги не перебираются
            e_lists = [[(0,)] if e in controls else e_options for e in extras]
            for e_tuple in itertools.product(*e_lists):
                q_map = dict(zip(independents, q_tuple))
                e_map = dict(zip(extras, e_tuple))
                cols = _ardl_columns(independents, extras, p, q_map, e_map)
                if len(cols) < 1:
                    continue
                if not any(q_map[f] is not None for f in independents):
                    continue    # нужен хотя бы один экономический фактор
                y, X = _ardl_frame(df, dependent, independents, extras, p, q_map, e_map)
                if len(y) <= len(cols) + 1:
                    continue    # нет степеней свободы для оценки
                m = sm.OLS(y, sm.add_constant(X)).fit()
                pv = m.pvalues.drop("const")
                if full_diag or pv.max() < sig_level:
                    a = _ols_assumptions(m)
                else:
                    a = {k_: np.nan for k_ in ("BG_p", "BP_p", "White_p", "JB_p", "RESET_p", "DW", "VIF_max")}
                n_lags = sum(1 for c in cols if re.search(r"_L[1-9]$", c))
                parts = [f"y:[{_fmt_lags(p) if p else '—'}]"]
                parts += [f"{f}:[{_fmt_lags(q_map[f])}]" for f in independents if q_map[f] is not None]
                parts += [f"{e}:[{'—' if e_map[e] is None else _fmt_lags(e_map[e])}]" for e in extras]
                tests = [a["BG_p"], a["BP_p"], a["White_p"], a["JB_p"], a["RESET_p"]]
                tests_ok = (not np.isnan(a["JB_p"])) and all((t > diag_level) for t in tests if not np.isnan(t))
                rows.append({
                    "spec": "ARDL(" + "; ".join(parts) + ")",
                    "p": p, "q_map": q_map, "e_map": e_map,
                    "k": len(cols), "n": int(len(y)),
                    "R2": float(m.rsquared), "adjR2": float(m.rsquared_adj),
                    "AIC": float(m.aic), "BIC": float(m.bic),
                    "F": float(m.fvalue), "pF": float(m.f_pvalue),
                    "max_p": float(pv.max()),
                    "sig_ok": bool(pv.max() < sig_level),
                    "diag_ok": bool(tests_ok and a["VIF_max"] <= vif_max),
                    "has_lag": n_lags > 0,
                    "k_ok": (len(cols) - sum(1 for e in extras if e in controls)) <= max_regressors,
                    "lag0_ok": all(0 in _lag_tuple(q_map[f]) for f in independents if q_map[f] is not None),
                    "MAE": float(np.mean(np.abs(np.asarray(m.resid)))),
                    **a,
                })
    return pd.DataFrame(rows)


def select_ardl_structure(df, dependent, independents, extras, optional_factors=None,
                          max_ar_lag=MAX_AR_LAG, max_dl_lag=MAX_DL_LAG,
                          max_regressors=MAX_REGRESSORS, require_lags=REQUIRE_LAGS,
                          require_crisis=REQUIRE_CRISIS, sig_level=SIG_LEVEL,
                          diag_level=DIAG_LEVEL, vif_max=VIF_MAX,
                          controls=(), require_lag0=REQUIRE_LAG0):
    """
    Выбор структуры ARDL по трём группам требований.

    Спецификация ДОПУСТИМА, если одновременно:
      1) все коэффициенты (кроме константы) значимы на уровне sig_level (10 %);
      2) выполняются предпосылки МНК: нет автокорреляции (Бройш–Годфри), нет
         гетероскедастичности (Бройш–Паган, Уайт), остатки нормальны (Жарка–Бера),
         функциональная форма верна (RESET), VIF <= vif_max;
      3) есть хотя бы один лаг (require_lags) и сохранена кризисная переменная
         (require_crisis).

    Этап 1: пул = факторы, отобранные по корреляционной матрице (core).
    Этап 2: если на core допустимых спецификаций нет, пул расширяется остальными
            кандидатами (optional_factors) — они допускаются в модель ТОЛЬКО потому,
            что без них требования не выполнить; в таблице они помечены.
    Среди допустимых выбирается максимальный скорректированный R² (затем — минимальный BIC).
    """
    print("\n" + "." * 70)
    print("ШАГ 5: Выбор структуры ARDL — значимость + предпосылки МНК + лаги")
    print("." * 70)

    def finalize(table):
        table["valid"] = (table["sig_ok"] & table["diag_ok"] & table["k_ok"]
                          & (table["has_lag"] | (not require_lags))
                          & (table["lag0_ok"] | (not require_lag0)))
        return table

    kw = dict(max_ar_lag=max_ar_lag, max_dl_lag=max_dl_lag, max_regressors=max_regressors,
              require_crisis=require_crisis, sig_level=sig_level,
              diag_level=diag_level, vif_max=vif_max,
              controls=tuple(controls), require_lag0=require_lag0)
    pool = list(independents)
    table = finalize(_search_specs(df, dependent, pool, extras, **kw))
    expanded = False
    if table.empty or not table["valid"].any():
        extra_f = [f for f in (optional_factors or []) if f not in pool]
        if extra_f:
            print(f"  На факторах корреляционного отбора {pool} допустимых спецификаций нет — "
                  f"пул расширяется: +{extra_f}")
            pool = pool + extra_f
            table = finalize(_search_specs(df, dependent, pool, extras, **kw))
            expanded = True
    if table.empty:
        raise ValueError("Не удалось построить ни одной спецификации ARDL.")

    warning = None
    cand = table[table["valid"]]
    if cand.empty:
        warning = ("Ни одна спецификация не удовлетворила всем требованиям одновременно — "
                   "выбрана лучшая по значимости и диагностике.")
        print("  ВНИМАНИЕ:", warning)
        cand = table[table["sig_ok"] & table["k_ok"] & (table["has_lag"] | (not require_lags))
                     & (table["lag0_ok"] | (not require_lag0))]
        if cand.empty:
            cand = table
    best = cand.sort_values(["adjR2", "BIC"], ascending=[False, True]).iloc[0]

    show = table.sort_values(["valid", "adjR2"], ascending=[False, False])
    print(f"\n  Перебрано спецификаций: {len(table)}; допустимых: {int(table['valid'].sum())}")
    for _, r_ in show[show["valid"]].head(8).iterrows():
        mark = "  <-- выбрано" if r_["spec"] == best["spec"] else ""
        print(f"   {r_['spec']:<48} n={int(r_['n'])} adjR2={r_['adjR2']:.3f} "
              f"BIC={r_['BIC']:.1f} max p={r_['max_p']:.3f}{mark}")

    final_factors = [f for f in pool if best["q_map"][f] is not None]
    kept_extras = [e for e in extras if best["e_map"][e] is not None]
    dropped = [f for f in pool if best["q_map"][f] is None] + \
              [e for e in extras if best["e_map"][e] is None]
    added = [f for f in final_factors if f not in independents]
    print(f"\n  Выбрано: {best['spec']}")
    if added:
        print(f"  Дополнительные факторы сверх корреляционного отбора: {added}")

    return {
        "p": tuple(best["p"]),
        "q_map": dict(best["q_map"]),
        "e_map": dict(best["e_map"]),
        "pool": pool,
        "independents": final_factors,
        "extras": kept_extras,
        "added_factors": added,
        "dropped": dropped,
        "expanded": expanded,
        "spec": best["spec"],
        "table": table,
        "bic": float(best["BIC"]),
        "aic": float(best["AIC"]),
        "warning": warning,
    }


def fit_ardl(df, dependent, independents, extras, p, q_map, e_map=None):
    """
    Оценивает выбранную спецификацию ARDL на максимально полном образце,
    считает робастные (HC3) p-значения и возвращает полный набор результатов.
    """
    e_map = e_map if e_map is not None else {e: (0,) for e in extras}
    kept_extras = [e for e in extras if e_map.get(e) is not None]
    kept_factors = [f for f in independents if q_map.get(f) is not None]
    y_clean, X_clean = _ardl_frame(df, dependent, independents, extras, p, q_map, e_map)
    Xc = sm.add_constant(X_clean)
    model = sm.OLS(y_clean, Xc).fit()

    Xv = Xc.values.astype(float)
    beta = np.asarray(model.params, dtype=float)
    se_hc3, p_hc3 = robust_pvalues(Xv, np.asarray(model.resid, dtype=float), beta)

    names = list(model.params.index)
    resid = np.asarray(model.resid, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    y_true = np.asarray(y_clean, dtype=float)
    mae = float(np.mean(np.abs(y_true - fitted)))
    mape = float(np.mean(np.abs((y_true - fitted) / (y_true + 1e-10))) * 100)

    print(f"\n{'.'*60}")
    print("ИТОГОВАЯ МОДЕЛЬ ARDL")
    print(f"{'.'*60}")
    print(f"  Регрессоры: {[v.replace('y_L', dependent + '_L') for v in names[1:]]}; n = {int(model.nobs)}")
    print(f"  R² = {model.rsquared:.4f}, скорр. R² = {model.rsquared_adj:.4f}")
    print(f"  AIC = {model.aic:.4f}, BIC = {model.bic:.4f}")
    print(f"  F-стат = {model.fvalue:.2f} (p={model.f_pvalue:.4f})")
    print(f"  MAE = {mae:.2f} п.п.")
    print("\n  Коэффициенты (p — классический, p_HC3 — робастный):")
    for i, var in enumerate(names):
        pv = float(model.pvalues[var])
        ph = float(p_hc3[i])
        stars = "***" if ph < 0.01 else ("**" if ph < 0.05 else ("*" if ph < 0.10 else ""))
        print(f"    {var.replace('y_L', dependent + '_L'):<25} {float(model.params[var]):>10.4f}  p={pv:.4f}  p_HC3={ph:.4f} {stars}")

    formula_parts = []
    for var in names:
        coef = float(model.params[var])
        formula_parts.append(f"{coef:+.4f}" if var == "const"
                             else f"{coef:+.4f}·{var.replace('y_L', dependent + '_L')}")
    print(f"\n  Финальная формула модели:")
    print(f"    {dependent} = " + " ".join(formula_parts))

    return {
        "model": model,
        "info": {
            "p": p, "q_map": q_map, "e_map": e_map,
            "independents": kept_factors, "extras": kept_extras,
            "factors_present": set(kept_factors),
        },
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "pvalues_hc3": dict(zip(names, p_hc3)),
        "bse_hc3": dict(zip(names, se_hc3)),
        "residuals": pd.Series(resid, index=y_clean.index),
        "fittedvalues": pd.Series(fitted, index=y_clean.index),
        "rsquared": float(model.rsquared),
        "rsquared_adj": float(model.rsquared_adj),
        "aic": float(model.aic),
        "bic": float(model.bic),
        "f_stat": float(model.fvalue),
        "f_pval": float(model.f_pvalue),
        "n_obs": int(model.nobs),
        "k_vars": int(len(names) - 1),
        "mape": mape,
        "mae": mae,
    }


def recursive_forecast(params, df, dependent, factor_paths, dummy_paths, horizon=4,
                        with_components=False):
    """
    Рекурсивный прогноз ARDL на horizon шагов вперёд.

    factor_paths — {фактор: [значения для t+1, t+2, ...]}
    dummy_paths  — {фиктивная: [значения для t+1, t+2, ...]}
    Модель применяется шаг за шагом: оценённое значение t+1 становится
    y(t) при расчёте t+2, поэтому прогноз учитывает авторегрессию.
    """
    y_hist = list(df[dependent].dropna().values.astype(float))
    N = len(y_hist)
    y_series = list(y_hist)
    factor_series = {f: list(df[f].dropna().values.astype(float)) + list(path)
                     for f, path in factor_paths.items()}
    dummy_series = {d: list(df[d].dropna().values.astype(float)) + list(path)
                    for d, path in dummy_paths.items()}

    path, comps = [], []
    for h in range(horizon):
        yhat = 0.0
        step = {}
        for var, coef in params.items():
            coef = float(coef)
            if var == "const":
                yhat += coef
                step[var] = coef
                continue
            if var.startswith("y_L"):
                l = int(var.split("_L")[1])
                val = y_series[N + h - l]
            elif var in dummy_series:
                val = dummy_series[var][N + h]
            else:
                base = var.split("_L")[0]
                l = int(var.split("_L")[1]) if "_L" in var else 0
                src = factor_series if base in factor_series else dummy_series
                val = src[base][N + h - l]
            yhat += coef * val
            step[var] = coef * val
        y_series.append(yhat)
        path.append(yhat)
        comps.append(step)

    return (path, comps) if with_components else path


def forecast_interval(ardl_result, df, dependent, factor_paths, dummy_paths, horizon=4,
                      levels=(0.80, 0.90, 0.95), n_sim=20000, seed=42):
    """
    Интервальный прогноз ARDL методом Монте-Карло.

    В каждой из n_sim траекторий: (1) коэффициенты берутся из многомерного нормального
    распределения N(β̂, Cov(β̂)) — учитывается неопределённость оценок; (2) к прогнозу
    каждого года добавляется случайная ошибка N(0, s²); (3) смоделированное значение
    используется как y(t) в следующих шагах рекурсии, поэтому накопление ошибки
    учитывается. Границы интервала — квантили полученных траекторий.

    Возвращает {"point": [...], "levels": {уровень: {"lower": [...], "upper": [...]}}}.
    """
    model = ardl_result["model"]
    names = list(model.params.index)
    beta = model.params.values.astype(float)
    cov = model.cov_params().values.astype(float)
    sigma = float(np.sqrt(model.scale))
    rng = np.random.default_rng(seed)
    betas = rng.multivariate_normal(beta, cov, size=n_sim)
    eps = rng.normal(0.0, sigma, size=(n_sim, horizon))

    y_hist = df[dependent].dropna().values.astype(float)
    N = len(y_hist)
    Y = np.zeros((n_sim, N + horizon))
    Y[:, :N] = y_hist
    factor_series = {f: list(df[f].dropna().values.astype(float)) + list(path)
                     for f, path in factor_paths.items()}
    dummy_series = {d: list(df[d].dropna().values.astype(float)) + list(path)
                    for d, path in dummy_paths.items()}

    for h in range(horizon):
        yhat = np.zeros(n_sim)
        for j, var in enumerate(names):
            if var == "const":
                val = 1.0
            elif var.startswith("y_L"):
                val = Y[:, N + h - int(var.split("_L")[1])]
            elif var in dummy_series:
                val = dummy_series[var][N + h]
            else:
                base = var.split("_L")[0]
                l = int(var.split("_L")[1]) if "_L" in var else 0
                src = factor_series if base in factor_series else dummy_series
                val = src[base][N + h - l]
            yhat = yhat + betas[:, j] * val
        Y[:, N + h] = yhat + eps[:, h]

    sims = Y[:, N:]
    out = {"point": recursive_forecast(dict(zip(names, beta)), df, dependent,
                                       factor_paths, dummy_paths, horizon),
           "levels": {}}
    for lvl in levels:
        lo = np.percentile(sims, (1 - lvl) / 2 * 100, axis=0)
        hi = np.percentile(sims, (1 + lvl) / 2 * 100, axis=0)
        out["levels"][lvl] = {"lower": lo.tolist(), "upper": hi.tolist()}
    return out


# 6. ДИАГНОСТИКА МОДЕЛИ

def ljung_box_test(residuals: pd.Series, lags: int = 1) -> dict:
    # Тест Льюнга-Бокса на автокорреляцию остатков.
    print(f"\n Тест Льюнга-Бокса (автокорреляция) ")
    lb = acorr_ljungbox(residuals, lags=[lags])
    stat = float(lb['lb_stat'].iloc[-1])
    pval = float(lb['lb_pvalue'].iloc[-1])
    concl = " ЕСТЬ АВТОКОРРЕЛЯЦИЯ" if pval < 0.05 else " АВТОКОРРЕЛЯЦИИ НЕТ"
    print(f"  LB-стат={stat:.4f}, p={pval:.4f} → {concl}")
    return {"statistic": stat, "p_value": pval, "conclusion": concl}


def white_test(residuals: pd.Series, fitted: pd.Series) -> dict:
    # Тест Уайта на гетероскедастичность.
    print(f"\n Тест Уайта (гетероскедастичность) ")
    n = len(residuals)
    resid_sq = residuals ** 2
    X = sm.add_constant(pd.DataFrame({"fitted": fitted, "fitted_sq": fitted ** 2}))
    m = sm.OLS(resid_sq, X).fit()
    lm_stat = n * m.rsquared
    pval = 1 - chi2.cdf(lm_stat, 2)
    concl = " ЕСТЬ ГЕТЕРОСКЕДАСТИЧНОСТЬ" if pval < 0.05 else " ГЕТЕРОСКЕДАСТИЧНОСТИ НЕТ"
    print(f"  LM={lm_stat:.4f}, p={pval:.4f} → {concl}")
    return {"statistic": lm_stat, "p_value": pval, "conclusion": concl}


def normality_test(residuals: pd.Series) -> dict:
    # Тест Жарка-Бера на нормальность.
    print(f"\n Тест Жарка-Бера (нормальность) ")
    jb, jb_p, sk, ku = jarque_bera(residuals)
    is_norm = jb_p > 0.05
    concl = " НОРМАЛЬНОСТЬ НЕ ОТВЕРГАЕТСЯ" if is_norm else " НОРМАЛЬНОСТЬ ОТВЕРГАЕТСЯ"
    print(f"  JB={jb:.4f}, p={jb_p:.4f}")
    print(f"  Skewness={sk:.4f}, Kurtosis={ku:.4f}")
    print(f"  → {concl}")
    return {"jb_stat": jb, "jb_p": jb_p, "skewness": sk, "kurtosis": ku,
            "is_normal": is_norm, "conclusion": concl}


def run_full_diagnostics(residuals: pd.Series, fitted: pd.Series) -> dict:
    # Полная диагностика модели.
    print("\n" + "." * 70)
    print("ШАГ 6: Диагностика модели")
    print("." * 70)
    return {
        "ljung_box": ljung_box_test(residuals),
        "white": white_test(residuals, fitted),
        "normality": normality_test(residuals),
    }


# 7. ВИЗУАЛИЗАЦИЯ

def plot_actual_vs_fitted(actual: pd.Series, fitted: pd.Series,
                          title: str, save_path: str = None):
    # График фактических и прогнозных значений.
    plt.figure(figsize=(12, 6))
    plt.plot(actual.index, actual.values, "o-", label="Фактические", linewidth=2, markersize=4)
    plt.plot(fitted.index, fitted.values, "s--", label="Прогнозные", linewidth=2, markersize=4)
    plt.title(title, fontsize=14)
    plt.xlabel("Период", fontsize=12)
    plt.ylabel("Значение", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"График сохранён: {save_path}")
    plt.close()


def plot_residuals_analysis(residuals: pd.Series, save_path: str = None):
    # Комплексный график остатков.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Остатки во времени
    axes[0, 0].plot(range(len(residuals)), residuals.values, "o-", markersize=4)
    axes[0, 0].axhline(y=0, color="r", linestyle="--", linewidth=1)
    axes[0, 0].set_title("Остатки во времени")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Гистограмма
    axes[0, 1].hist(residuals, bins=15, edgecolor="black", alpha=0.7, density=True)
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[0, 1].plot(x, np.exp(-0.5 * ((x - residuals.mean()) / residuals.std())**2) /
                    (residuals.std() * np.sqrt(2 * np.pi)), "r-", lw=2, label="Нормальное")
    axes[0, 1].set_title("Распределение остатков")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Остатки vs наблюдения
    axes[1, 1].scatter(range(len(residuals)), residuals.values, alpha=0.7)
    axes[1, 1].axhline(y=0, color="r", linestyle="--", linewidth=1)
    axes[1, 1].set_title("Остатки (проверка гетероскедастичности)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"График остатков сохранён: {save_path}")
    plt.close()


def plot_correlation_matrix(corr: pd.DataFrame, title: str = "Корреляционная матрица",
                            save_path: str = None):
    # Тепловая карта корреляций (на уже посчитанной матрице).
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black", fontsize=10)
    plt.colorbar(im, label="Корреляция")
    plt.title(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_forecast(actual: pd.Series, fitted: pd.Series,
                  forecast: list = None, save_path: str = None):
    # Факт, прогнозные значения и рекурсивный прогноз ARDL.
    plt.figure(figsize=(12, 6))

    plt.plot(actual.index, actual.values, "o-", label="Фактические", linewidth=2, markersize=4)
    plt.plot(fitted.index, fitted.values, "s--", label="Модель (in-sample)", linewidth=2, markersize=4)

    if forecast:
        last_year = int(actual.index[-1])
        fc_years = [last_year + i + 1 for i in range(len(forecast))]
        plt.plot([last_year] + fc_years, [float(actual.values[-1])] + list(forecast),
                 "d-.", color="red", label="Прогноз ARDL (рекурсивный)",
                 linewidth=2, markersize=6)

    plt.title("Фактические, прогнозные значения и прогноз ARDL", fontsize=14)
    plt.xlabel("Период", fontsize=12)
    plt.ylabel("Значение", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"График с прогнозом сохранён: {save_path}")
    plt.close()


# 8. ГЛАВНЫЙ СКРИПТ

def main():
    # Полный цикл эконометрического исследования (только ARDL).
    print("\n" + "-" * 70)
    print(" ЭКОНОМЕТРИЧЕСКОЕ ИССЛЕДОВАНИЕ")
    print(" Зависимость: темп прироста импорта HS 16–22 (Республика Беларусь)")
    print(" Отбор независимых факторов: корреляционная матрица")
    print(" Модель: ARDL с отбором значимых лагов")
    print("-" * 70)

    filepath = "data.xlsx"

    # 1. Загрузка
    df, df_levels = load_and_prepare_data(filepath)

    # Две корреляционные матрицы: по уровням (как в Excel) и по рядам модели
    corr_matrices = build_correlation_matrices(df, df_levels)
    plot_correlation_matrix(
        corr_matrices["model"],
        title="Корреляционная матрица по рядам модели (FAO — темп прироста)",
        save_path="correlation_matrix.png",
    )
    plot_correlation_matrix(
        corr_matrices["levels"],
        title="Корреляционная матрица по уровням (как в Excel)",
        save_path="correlation_matrix_levels.png",
    )

    # 2. Отбор независимых факторов по корреляционной матрице
    # D_2008 (если включён флаг) — постоянный контрольный переменный:
    # он не конкурирует за два слота факторов, а всегда остаётся в модели
    permanent_controls = get_permanent_controls(df)
    screen = screen_factors_by_correlation(
        df, dependent=DEPENDENT, candidates=FACTORS,
        r_threshold=R_THRESHOLD, r_collinear=R_COLLINEAR, controls=list(EXTRAS),
        corr=corr_matrices["model"],
    )
    selected_factors = screen["selected"]
    if not selected_factors:
        print("\nПредупреждение: ни один фактор не прошёл корреляционный отбор!")
        return

    # Непрерывные факторы идут в ARDL с лагами, фиктивные — как контрольные
    selected_dummies = [f for f in selected_factors
                        if DUMMY_PATTERN.fullmatch(str(f).lower().strip())]
    independents = [f for f in selected_factors if f not in selected_dummies]
    extras = selected_dummies + permanent_controls

    # 3. Стационарность — только для переменных модели (зависимая + отобранные факторы)
    stat_results = test_all_stationarity(df, columns=[DEPENDENT] + independents)

    # 5. ARDL: систематический выбор порядков лагов + оценка
    structure = select_ardl_structure(
        df,
        dependent=DEPENDENT,
        independents=independents,
        extras=extras,
        controls=permanent_controls,
    )
    ardl_result = fit_ardl(
        df,
        dependent=DEPENDENT,
        independents=structure["pool"],
        extras=extras,
        p=structure["p"],
        q_map=structure["q_map"],
        e_map=structure["e_map"],
    )

    # Мультиколлинеарность — по регрессорам итогового уравнения
    vif_results = model_vif(ardl_result)

    # 6. Диагностика ARDL
    diag = run_full_diagnostics(ardl_result["residuals"], ardl_result["fittedvalues"])

    # 7. Визуализация
    print("\n" + "." * 70)
    print("ШАГ 7: Визуализация")
    print("." * 70)

    plot_actual_vs_fitted(
        df[DEPENDENT].loc[ardl_result["fittedvalues"].index],
        ardl_result["fittedvalues"],
        title="Фактические и прогнозные значения темпа прироста импорта (ARDL)",
        save_path="regression_analysis.png",
    )

    plot_residuals_analysis(ardl_result["residuals"], save_path="residuals_analysis.png")

    # Базовый сценарий для графика: факторы продолжают последнее значение,
    # кризисных лет нет — прогноз считается рекурсивно по уравнению ARDL
    horizon = 4
    factor_paths = {f: [float(df[f].dropna().iloc[-1])] * horizon
                   for f in ardl_result["info"]["independents"]}
    dummy_paths = {d: [0.0] * horizon for d in ardl_result["info"]["extras"]}
    base_forecast = recursive_forecast(
        ardl_result["params"], df, DEPENDENT, factor_paths, dummy_paths, horizon=horizon)

    plot_forecast(
        df[DEPENDENT].loc[ardl_result["fittedvalues"].index],
        ardl_result["fittedvalues"],
        forecast=base_forecast,
        save_path="forecast_plot.png"
    )

    # Итог
    print("\n" + "." * 70)
    print("Итоговое резюме")
    print("." * 70)
    print(f"\n1. Корреляционный отбор факторов (|r| ≥ {R_THRESHOLD}, не более {MAX_FACTORS}):")
    for row in screen["table"]:
        print(f"   {row['factor']:>12}: r={row['r_dependent']:+.3f}, p={row['p_value']:.4f} → {row['reason']}")
    print(f"   Отобранные факторы: {selected_factors}")
    print(f"   В ARDL с лагами: {independents}; контрольные фиктивные: {extras}")

    print(f"\n2. Стационарность:")
    for v, r in stat_results.items():
        if not v.startswith("Δ"):
            print(f"   {v:>15}: {r['conclusion']} (p={r['p_value']:.4f})")

    print(f"\n3. Мультиколлинеарность:")
    for _, row in vif_results.iterrows():
        vif_status = "Высокая" if row["VIF"] > 10 else "Норма"
        print(f"   {row['variable']:>15}: VIF={row['VIF']:.2f} → {vif_status}")

    spec_txt = structure["spec"]
    print(f"\n4. ARDL — спецификация {spec_txt}")
    print(f"   R² = {ardl_result['rsquared']:.4f}")
    print(f"   Скорр. R² = {ardl_result['rsquared_adj']:.4f}")
    print(f"   AIC = {ardl_result['aic']:.4f}")
    print(f"   BIC = {ardl_result['bic']:.4f}")
    print(f"   Факторы с лагами: {ardl_result['info']['independents']}; "
          f"контрольные фиктивные: {ardl_result['info']['extras']}")

    print(f"\n5. Диагностика остатков:")
    print(f"   Автокорреляция: {diag['ljung_box']['conclusion']}")
    print(f"   Гетероскедастичность: {diag['white']['conclusion']}")
    print(f"   Нормальность: {diag['normality']['conclusion']}")

# Экономическая интерпретация
    print(f"\n6. Экономическая интерпретация модели:")

    var_names_map = {
        "GDP": "темпа прироста ВВП",
        "FAO": "мировых цен на продовольствие (индекс FAO)",
        "REER_IPC": "реального эффективного курса (по ИПЦ)",
        "REER_PPI": "реального эффективного курса (по ИЦП)",
        "y": "темпа прироста импорта прошлых периодов"
    }

    found_any = False
    for var, coef in ardl_result["params"].items():
        if var == "const":
            print(f"   • Автономная динамика: При неизменности внешнеэкономических факторов, средний \n"
                  f"     базисный темп прироста импорта составляет {coef:.3f}%.")
            continue

        # Фиктивные переменные
        if DUMMY_PATTERN.fullmatch(var.lower()):
            print(f"\n   • Фиктивная переменная кризисных лет ({var}):")
            print(f"     Вклад в отклонение темпа прироста импорта от тренда составляет {coef:+.3f} п.п.")
            found_any = True
            continue

        # Разделяем имя и лаг
        base_name = var.split('_L')[0] if '_L' in var else var
        lag_val = var.split('_L')[1] if '_L' in var else "0"

        friendly_name = var_names_map.get(base_name, base_name)
        direction = "увеличению" if coef > 0 else "снижению"
        abs_coef = abs(coef)

        # Описание периода
        if lag_val == "0":
            period_text = "в текущем периоде"
        else:
            # Склонение слова "период"
            p_suffix = "год" if lag_val == "1" else "года"
            period_text = f"с задержкой (лагом) в {lag_val} {p_suffix}"

        print(f"\n   • Фактор {friendly_name} ({var}):")
        print(f"     Увеличение показателя на 1% {period_text}, при прочих равных условиях,"
              f" приводит к {direction} темпа прироста импорта в среднем на {abs_coef:.3f} п.п.")
        found_any = True

    if not found_any:
        print("   • Статистически значимых факторов для анализа не выявлено.")


if __name__ == "__main__":
    results = main()