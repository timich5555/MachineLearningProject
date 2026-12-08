from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D


# ============================================================
# НАСТРОЙКИ И ПУТИ ПРОЕКТА
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"

MERGED_RAW_FILE = OUTPUT_DIR / "merged_raw.csv"
PHQ9_SCORED_FILE = OUTPUT_DIR / "phq9_scored.csv"
DATASET_FILE = OUTPUT_DIR / "model_dataset.csv"
DICTIONARY_FILE = OUTPUT_DIR / "feature_dictionary.csv"
SUMMARY_FILE = OUTPUT_DIR / "group_means.csv"

NHANES_FILES = [
    "DEMO_L.XPT",
    "DPQ_L.XPT",
    "SLQ_L.XPT",
    "SMQ_L.XPT",
    "ALQ_L.XPT",
    "PAQ_L.XPT",
    "FSQ_L.XPT",
    "INQ_L.XPT",
]

TARGET = "PHQ9_total"
TARGET_NAME = "Суммарный балл PHQ-9"

FEATURE_NAMES = {
    "RIDAGEYR": "Возраст участника",
    "RIAGENDR": "Пол участника",
    "DMDEDUC2": "Уровень образования",
    "DMDMARTZ": "Семейное положение",
    "INDFMPIR": "Отношение дохода семьи к уровню бедности",
    "DMDHHSIZ": "Размер домохозяйства",
    "average_sleep_hours": "Средняя продолжительность сна",
    "SMQ020": "Курение: не менее 100 сигарет за жизнь",
    "SMQ040": "Текущая частота курения",
    "ALQ121": "Примерное число случаев употребления алкоголя в год",
    "ALQ130": "Число порций алкоголя за день употребления",
    "ALQ142": "Примерное число эпизодов интенсивного употребления алкоголя в год",
    "moderate_activity_min_week": "Умеренная физическая активность в неделю",
    "vigorous_activity_min_week": "Интенсивная физическая активность в неделю",
    "sedentary_minutes": "Время сидения в день",
    "FSDAD": "Продовольственная обеспеченность взрослых",
    "INQ300": "Наличие сбережений свыше 5000 долларов",
    "moderate_activity_category": "Категория умеренной физической активности",
    "vigorous_activity_category": "Категория интенсивной физической активности",
}

CATEGORICAL_LABELS = {
    "RIAGENDR": {1: "Мужской", 2: "Женский"},
    "DMDEDUC2": {
        1: "Ниже 9 классов",
        2: "9–11 классов",
        3: "Школа / GED",
        4: "Колледж / associate",
        5: "Бакалавриат и выше",
    },
    "DMDMARTZ": {
        1: "В браке / партнёрство",
        2: "Вдовец / разведён / раздельно",
        3: "Никогда не состоял в браке",
    },
    "DMDHHSIZ": {
        1: "1 человек",
        2: "2 человека",
        3: "3 человека",
        4: "4 человека",
        5: "5 человек",
        6: "6 человек",
        7: "7 и более",
    },
    "SMQ020": {0: "Нет", 1: "Да"},
    "SMQ040": {
        1: "Каждый день",
        2: "В некоторые дни",
        3: "В настоящее время не курит",
    },
    "FSDAD": {
        1: "Полная обеспеченность",
        2: "Пограничная обеспеченность",
        3: "Низкая обеспеченность",
        4: "Очень низкая обеспеченность",
    },
    "INQ300": {0: "Нет", 1: "Да"},
    "moderate_activity_category": {
        "low": "Низкая",
        "medium": "Средняя",
        "high": "Высокая",
    },
    "vigorous_activity_category": {
        "low": "Низкая",
        "medium": "Средняя",
        "high": "Высокая",
    },
}

CONTINUOUS_FEATURES = [
    "RIDAGEYR",
    "INDFMPIR",
    "average_sleep_hours",
    "ALQ121",
    "ALQ130",
    "ALQ142",
    "moderate_activity_min_week",
    "vigorous_activity_min_week",
    "sedentary_minutes",
]

CATEGORICAL_FEATURES = list(CATEGORICAL_LABELS.keys())

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def clean_byte_string(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip()
    if (value.startswith("b'") and value.endswith("'")) or (
        value.startswith('b"') and value.endswith('"')
    ):
        value = value[2:-1]
    value = value.strip().upper()
    return np.nan if value in ("", "NAN", "NONE") else value


def weekly_frequency(frequency, unit):
    if pd.isna(frequency) or frequency < 0:
        return np.nan
    if frequency == 0:
        return 0.0
    if pd.isna(unit):
        return np.nan

    unit = clean_byte_string(unit)
    conversion = {"D": 7.0, "W": 1.0, "M": 12.0 / 52.0, "Y": 1.0 / 52.0}
    if unit not in conversion:
        return np.nan
    return float(frequency) * conversion[unit]


def activity_minutes_per_week(frequency, unit, duration):
    sessions = weekly_frequency(frequency, unit)
    if pd.isna(sessions):
        return np.nan
    if sessions == 0:
        return 0.0
    if pd.isna(duration) or duration <= 0:
        return np.nan
    return sessions * float(duration)


def annual_frequency(value):
    if pd.isna(value):
        return np.nan
    mapping = {
        0: 0.0,
        1: 365.0,
        2: 330.0,
        3: 182.0,
        4: 104.0,
        5: 52.0,
        6: 30.0,
        7: 12.0,
        8: 9.0,
        9: 4.5,
        10: 1.0,
    }
    return mapping.get(float(value), np.nan)


def activity_category(series):
    result = pd.Series(pd.NA, index=series.index, dtype="object")
    valid = series.dropna()
    if valid.empty:
        return result

    q1 = valid.quantile(1 / 3)
    q2 = valid.quantile(2 / 3)

    result.loc[valid.index[valid <= q1]] = "low"
    if q2 > q1:
        result.loc[valid.index[(valid > q1) & (valid <= q2)]] = "medium"
    if valid.max() > q2:
        result.loc[valid.index[valid > q2]] = "high"
    return result


def safe_filename(text):
    replacements = {
        " ": "_",
        "/": "_",
        "\\": "_",
        ":": "_",
        ",": "",
        "(": "",
        ")": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def save_figure(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# ЭТАП 1: ОБЪЕДИНЕНИЕ СЫРЫХ ФАЙЛОВ NHANES (ex main.py)
# ============================================================

def step_merge_raw() -> pd.DataFrame:
    print("=" * 70)
    print("ЭТАП 1: ОБЪЕДИНЕНИЕ ФАЙЛОВ NHANES")
    print("=" * 70)

    tables = []
    for filename in NHANES_FILES:
        file_path = DATA_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Файл не найден: {file_path}")

        df = pd.read_sas(file_path, format="xport")
        df.columns = df.columns.str.strip()

        if "SEQN" not in df.columns:
            raise KeyError(f"В файле {filename} отсутствует столбец SEQN")

        duplicates = df["SEQN"].duplicated().sum()
        if duplicates > 0:
            raise ValueError(f"В {filename} обнаружены дубликаты SEQN ({duplicates})")

        print(f"  {filename}: {len(df)} строк, {len(df.columns)} столбцов")
        tables.append((filename, df))

    merged = tables[0][1].copy()
    for _, df in tables[1:]:
        merged = merged.merge(df, on="SEQN", how="outer", validate="one_to_one")

    merged = merged.sort_values("SEQN").reset_index(drop=True)

    numeric_columns = merged.select_dtypes(include="number").columns
    merged[numeric_columns] = merged[numeric_columns].mask(
        merged[numeric_columns].abs() < 1e-70, 0
    )

    merged.to_csv(MERGED_RAW_FILE, index=False, encoding="utf-8-sig")
    print(f"-> Сохранено: {MERGED_RAW_FILE} ({merged.shape[0]}x{merged.shape[1]})\n")
    return merged


# ============================================================
# ЭТАП 2: РАСЧЁТ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ PHQ-9 (ex prepare_data.py)
# ============================================================

def step_score_phq9(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 70)
    print("ЭТАП 2: ПОДСЧЁТ БАЛЛОВ PHQ-9")
    print("=" * 70)

    df = df.copy()
    phq_columns = [f"DPQ0{i}0" for i in range(1, 10)]

    missing_columns = [col for col in phq_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Не найдены столбцы PHQ-9: {missing_columns}")

    df[phq_columns] = df[phq_columns].apply(pd.to_numeric, errors="coerce")
    df[phq_columns] = df[phq_columns].replace([7, 9], np.nan)

    invalid_mask = df[phq_columns].notna() & ~df[phq_columns].isin([0, 1, 2, 3])
    if invalid_mask.any().any():
        raise ValueError("Обнаружены неожиданные значения в ответах PHQ-9.")

    df["PHQ9_total"] = df[phq_columns].sum(axis=1, min_count=9)
    df.to_csv(PHQ9_SCORED_FILE, index=False, encoding="utf-8-sig")

    valid_scores = df["PHQ9_total"].dropna()
    print(f"  Всего строк: {len(df)}, валидных PHQ-9: {len(valid_scores)}")
    if not valid_scores.empty:
        print(f"  Средний балл: {valid_scores.mean():.2f} (мин: {valid_scores.min()}, макс: {valid_scores.max()})")
    print(f"-> Сохранено: {PHQ9_SCORED_FILE}\n")
    return df


# ============================================================
# ЭТАП 3: ИНЖЕНЕРИЯ ПРИЗНАКОВ (ex prepare_features.py)
# ============================================================

def step_prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 70)
    print("ЭТАП 3: ПОДГОТОВКА ПРИЗНАКОВ И СЛОВАРЯ")
    print("=" * 70)

    df = df.copy()

    required_columns = [
        "SEQN", "PHQ9_total",
        "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "DMDMARTZ", "INDFMPIR", "DMDHHSIZ",
        "SLD012", "SLD013",
        "SMQ020", "SMQ040",
        "ALQ121", "ALQ130", "ALQ142",
        "PAD790Q", "PAD790U", "PAD800", "PAD810Q", "PAD810U", "PAD820", "PAD680",
        "FSDAD", "INQ300",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(f"Отсутствуют обязательные столбцы: {', '.join(missing)}")

    numeric_columns = [col for col in required_columns if col not in ("PAD790U", "PAD810U")]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    rows_before = len(df)
    df = df.loc[df["PHQ9_total"].notna() & df["PHQ9_total"].between(0, 27)].copy()
    print(f"  Фильтрация по цели: {rows_before} -> {len(df)} строк")

    # Демография
    df["DMDEDUC2"] = df["DMDEDUC2"].replace({7: np.nan, 9: np.nan})
    df.loc[~df["DMDEDUC2"].isin([1, 2, 3, 4, 5]), "DMDEDUC2"] = np.nan

    df["DMDMARTZ"] = df["DMDMARTZ"].replace({77: np.nan, 99: np.nan})
    df.loc[~df["DMDMARTZ"].isin([1, 2, 3]), "DMDMARTZ"] = np.nan

    # Сон
    valid_sleep = df["SLD012"].between(2, 14) & df["SLD013"].between(2, 14)
    df["average_sleep_hours"] = np.nan
    df.loc[valid_sleep, "average_sleep_hours"] = (
        5 * df.loc[valid_sleep, "SLD012"] + 2 * df.loc[valid_sleep, "SLD013"]
    ) / 7

    # Курение
    df["SMQ020"] = df["SMQ020"].replace({1: 1, 2: 0, 7: np.nan, 9: np.nan})
    df.loc[~df["SMQ020"].isin([0, 1]), "SMQ020"] = np.nan

    df["SMQ040"] = df["SMQ040"].replace({7: np.nan, 9: np.nan})
    df.loc[~df["SMQ040"].isin([1, 2, 3]), "SMQ040"] = np.nan

    # Алкоголь
    original_alq121 = df["ALQ121"].copy()
    df["ALQ121"] = original_alq121.map(annual_frequency)

    df["ALQ130"] = df["ALQ130"].replace({777: np.nan, 999: np.nan})
    df.loc[~df["ALQ130"].between(1, 15), "ALQ130"] = np.nan
    df.loc[original_alq121 == 0, "ALQ130"] = 0
    df.loc[df["ALQ121"].isna(), "ALQ130"] = np.nan

    df["ALQ142"] = df["ALQ142"].map(annual_frequency)

    # Физическая активность
    pa_num_cols = ["PAD790Q", "PAD800", "PAD810Q", "PAD820", "PAD680"]
    for col in pa_num_cols:
        df[col] = df[col].replace({7777: np.nan, 9999: np.nan})
        df.loc[df[col] < 0, col] = np.nan

    df["PAD790U"] = df["PAD790U"].map(clean_byte_string)
    df["PAD810U"] = df["PAD810U"].map(clean_byte_string)

    df["moderate_activity_min_week"] = [
        activity_minutes_per_week(f, u, d)
        for f, u, d in zip(df["PAD790Q"], df["PAD790U"], df["PAD800"])
    ]
    df["vigorous_activity_min_week"] = [
        activity_minutes_per_week(f, u, d)
        for f, u, d in zip(df["PAD810Q"], df["PAD810U"], df["PAD820"])
    ]
    df["sedentary_minutes"] = df["PAD680"]

    # Продовольственная безопасность и финансы
    df.loc[~df["FSDAD"].isin([1, 2, 3, 4]), "FSDAD"] = np.nan

    df["INQ300"] = df["INQ300"].replace({1: 1, 2: 0, 7: np.nan, 9: np.nan})
    df.loc[~df["INQ300"].isin([0, 1]), "INQ300"] = np.nan

    # Категории активности
    df["moderate_activity_category"] = activity_category(df["moderate_activity_min_week"])
    df["vigorous_activity_category"] = activity_category(df["vigorous_activity_min_week"])

    final_columns = ["SEQN", "PHQ9_total"] + list(FEATURE_NAMES.keys())
    dataset = df[final_columns].copy()

    feature_descriptions = {
        "SEQN": "NHANES participant identifier; not a predictor.",
        "PHQ9_total": "Target: sum of the nine PHQ-9 symptom items, valid range 0-27.",
        "RIDAGEYR": "Age in years; NHANES top-codes ages 80 and above as 80.",
        "RIAGENDR": "Sex: 1 = male, 2 = female.",
        "DMDEDUC2": "Education among adults aged 20+: 1 = <9th grade; 2 = 9-11th; 3 = high school/GED; 4 = some college/AA; 5 = college graduate+.",
        "DMDMARTZ": "Marital status: 1 = married/partner; 2 = widowed/divorced/separated; 3 = never married.",
        "INDFMPIR": "Family income-to-poverty ratio; 5.00 represents 5.00 or more.",
        "DMDHHSIZ": "Household size; 7 represents 7 or more people.",
        "average_sleep_hours": "Weighted average sleep: (5 * weekday + 2 * weekend) / 7; valid range 2-14.",
        "SMQ020": "Ever smoked at least 100 cigarettes: 1 = yes, 0 = no.",
        "SMQ040": "Current smoking frequency: 1 = every day, 2 = some days, 3 = not at all.",
        "ALQ121": "Estimated annual number of drinking occasions derived from past-year frequency categories.",
        "ALQ130": "Average drinks per drinking day (1-15); 0 if never drinks.",
        "ALQ142": "Estimated annual number of heavy drinking occasions.",
        "moderate_activity_min_week": "Estimated minutes per week of moderate-intensity leisure-time physical activity.",
        "vigorous_activity_min_week": "Estimated minutes per week of vigorous-intensity leisure-time physical activity.",
        "sedentary_minutes": "Minutes spent sitting on a typical day, from PAD680.",
        "FSDAD": "Adult food security category: 1 = full; 2 = marginal; 3 = low; 4 = very low.",
        "INQ300": "Family has more than $5,000 in savings/cash assets: 1 = yes, 0 = no.",
        "moderate_activity_category": "Alternative categorical version of moderate weekly activity: low, medium, high.",
        "vigorous_activity_category": "Alternative categorical version of vigorous weekly activity: low, medium, high.",
    }

    dictionary = pd.DataFrame({
        "feature": final_columns,
        "description": [feature_descriptions[col] for col in final_columns],
        "role": [
            "identifier" if col == "SEQN"
            else "target" if col == "PHQ9_total"
            else "predictor"
            for col in final_columns
        ],
    })

    dataset.to_csv(DATASET_FILE, index=False)
    dictionary.to_csv(DICTIONARY_FILE, index=False)

    print(f"-> Сохранено: {DATASET_FILE} ({dataset.shape[0]}x{dataset.shape[1]})")
    print(f"-> Сохранено: {DICTIONARY_FILE}\n")
    return dataset


# ============================================================
# ЭТАП 4: АНАЛИЗ И КЭШИРУЕМАЯ ВИЗУАЛИЗАЦИЯ (ex analyze_features.py)
# ============================================================

def _prepare_cat_data(df: pd.DataFrame, feature: str):
    data = df[[feature, TARGET]].dropna().copy()
    if data.empty:
        return data, []
    labels = CATEGORICAL_LABELS[feature]
    data[feature] = data[feature].map(labels)
    data = data.dropna(subset=[feature])
    order = [labels[val] for val in labels if labels[val] in data[feature].values]
    return data, order


def step_analyze_features(df: pd.DataFrame, force_plots: bool = False):
    print("=" * 70)
    print("ЭТАП 4: СТАТИСТИЧЕСКИЙ АНАЛИЗ И ГРАФИКИ")
    print("=" * 70)

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.loc[df[TARGET].notna()].copy()

    created_plots = 0
    skipped_plots = 0

    # 1. Scatterplots для непрерывных признаков
    for feature in CONTINUOUS_FEATURES:
        plot_path = PLOTS_DIR / f"scatter_{safe_filename(feature)}.png"
        if plot_path.exists() and not force_plots:
            skipped_plots += 1
            continue

        data = df[[feature, TARGET]].copy()
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
        data = data.dropna(subset=[feature, TARGET])
        if data.empty:
            continue

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=data, x=feature, y=TARGET, ax=ax,
            s=25, alpha=0.35, color="steelblue", edgecolor=None,
            label="Участники выборки",
        )

        try:
            grouped = data.copy()
            grouped["интервал"] = pd.qcut(grouped[feature], q=5, duplicates="drop")
            trend = (
                grouped.groupby("интервал", observed=True)
                .agg(x_mean=(feature, "mean"), y_mean=(TARGET, "mean"))
                .reset_index()
            )
            if len(trend) >= 2:
                ax.plot(
                    trend["x_mean"], trend["y_mean"],
                    marker="o", linewidth=2, color="darkorange",
                    label="Средний PHQ-9 по интервалам",
                )
        except (ValueError, TypeError):
            pass

        ax.set_title(f"Зависимость PHQ-9 от фактора «{FEATURE_NAMES[feature]}»", fontsize=12)
        ax.set_xlabel(FEATURE_NAMES[feature])
        ax.set_ylabel(TARGET_NAME)
        ax.legend(loc="best", frameon=True)

        save_figure(fig, plot_path)
        created_plots += 1
        print(f"  [Создан] {plot_path.name}")

    # 2. Swarmplots для категориальных признаков
    for feature in CATEGORICAL_FEATURES:
        plot_path = PLOTS_DIR / f"swarm_{safe_filename(feature)}.png"
        if plot_path.exists() and not force_plots:
            skipped_plots += 1
            continue

        data, order = _prepare_cat_data(df, feature)
        if data.empty or not order:
            continue

        fig, ax = plt.subplots(figsize=(11, 6))
        plot_data = data.sample(n=2500, random_state=42) if len(data) > 2500 else data

        sns.swarmplot(
            data=plot_data, x=feature, y=TARGET, order=order,
            ax=ax, size=3, color="steelblue", alpha=0.65,
        )

        means = data.groupby(feature, observed=True)[TARGET].mean().reindex(order)
        ax.scatter(
            np.arange(len(order)), means.values,
            marker="D", s=70, color="darkorange", zorder=5,
        )

        ax.legend(
            handles=[
                Line2D([], [], marker="o", linestyle="None", color="steelblue", markersize=5, label="Участник выборки"),
                Line2D([], [], marker="D", linestyle="None", color="darkorange", markersize=7, label="Среднее значение PHQ-9"),
            ],
            loc="best", frameon=True,
        )
        ax.set_title(f"Распределение PHQ-9 по фактору «{FEATURE_NAMES[feature]}»", fontsize=12)
        ax.set_xlabel(FEATURE_NAMES[feature])
        ax.set_ylabel(TARGET_NAME)
        ax.tick_params(axis="x", rotation=25)

        save_figure(fig, plot_path)
        created_plots += 1
        print(f"  [Создан] {plot_path.name}")

    print(f"  Графики: создано {created_plots}, пропущено (уже существуют) {skipped_plots}")

    # 3. Расчёт сводной таблицы групповых средних
    summary_rows = []

    for feature in CATEGORICAL_FEATURES:
        data, _ = _prepare_cat_data(df, feature)
        if data.empty:
            continue
        grouped = (
            data.groupby(feature, observed=True)[TARGET]
            .agg(["count", "mean", "std", "median"])
            .reset_index()
        )
        for _, row in grouped.iterrows():
            summary_rows.append({
                "feature": feature,
                "название_фактора": FEATURE_NAMES[feature],
                "тип_группировки": "Категория",
                "группа": row[feature],
                "число_наблюдений": int(row["count"]),
                "средний_PHQ9": row["mean"],
                "стандартное_отклонение_PHQ9": row["std"],
                "медиана_PHQ9": row["median"],
            })

    for feature in CONTINUOUS_FEATURES:
        data = df[[feature, TARGET]].copy()
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
        data = data.dropna(subset=[feature, TARGET])
        if data.empty or data[feature].nunique() < 2:
            continue
        try:
            data["группа"] = pd.qcut(data[feature], q=5, duplicates="drop")
        except ValueError:
            continue

        grouped = (
            data.groupby("группа", observed=True)[TARGET]
            .agg(["count", "mean", "std", "median"])
            .reset_index()
        )
        for _, row in grouped.iterrows():
            summary_rows.append({
                "feature": feature,
                "название_фактора": FEATURE_NAMES[feature],
                "тип_группировки": "Квантильный интервал",
                "группа": str(row["группа"]),
                "число_наблюдений": int(row["count"]),
                "средний_PHQ9": row["mean"],
                "стандартное_отклонение_PHQ9": row["std"],
                "медиана_PHQ9": row["median"],
            })

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(by=["feature", "средний_PHQ9"], ascending=[True, True])
        summary.to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")
        print(f"-> Сохранено: {SUMMARY_FILE}")


# ============================================================
# ТОЧКА ВХОДА
# ============================================================

def run_data_pipeline(force_plots: bool = False):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = step_merge_raw()
    df_scored = step_score_phq9(df_raw)
    df_dataset = step_prepare_features(df_scored)
    step_analyze_features(df_dataset, force_plots=force_plots)

    print("\n" + "=" * 70)
    print("ВЕСЬ ПАЙПЛАЙН ПОДГОТОВКИ ДАННЫХ УСПЕШНО ЗАВЕРШЁН")
    print("=" * 70)


if __name__ == "__main__":
    run_data_pipeline()