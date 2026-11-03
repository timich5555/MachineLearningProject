from pathlib import Path
import io
import base64

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, render_template, redirect, url_for, abort
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "output" / "model_dataset.csv"

app = Flask(__name__)

# Целевые признаки двух реализаций
PROJECTS = {
    "GT": {
        "target": "PHQ9_total",
        "target_name": "PHQ9_total — суммарный балл PHQ-9",
        "title": "Реализация Гареева",
        "subtitle": "Предсказание суммарного балла PHQ-9",
        "excluded_target": "INDFMPIR",
    },
    "VN": {
        "target": "INDFMPIR",
        "target_name": "INDFMPIR — отношение дохода семьи к уровню бедности",
        "title": "Реализация Валитова",
        "subtitle": "Предсказание относительного показателя дохода семьи",
        "excluded_target": "PHQ9_total",
    },
}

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
    "ALQ121": "Частота употребления алкоголя",
    "ALQ130": "Количество порций алкоголя за день употребления",
    "ALQ142": "Частота эпизодов интенсивного употребления алкоголя",
    "moderate_activity_min_week": "Умеренная физическая активность в неделю",
    "vigorous_activity_min_week": "Интенсивная физическая активность в неделю",
    "sedentary_minutes": "Время сидения в день",
    "FSDAD": "Продовольственная обеспеченность взрослых",
    "INQ300": "Наличие сбережений свыше 5000 долларов",
    "moderate_activity_category": "Категория умеренной физической активности",
    "vigorous_activity_category": "Категория интенсивной физической активности",
}

# Несмотря на числовое представление, эти признаки являются категориями.
CATEGORICAL_COLUMNS = [
    "RIAGENDR", "DMDEDUC2", "DMDMARTZ", "DMDHHSIZ",
    "SMQ020", "SMQ040", "FSDAD", "INQ300",
    "moderate_activity_category", "vigorous_activity_category",
]


def train_project_model(project_code):
    config = PROJECTS[project_code]
    df = pd.read_csv(DATA_FILE)

    target = config["target"]
    excluded = {target, config["excluded_target"], "SEQN"}

    feature_columns = [column for column in df.columns if column not in excluded]
    data = df[feature_columns + [target]].copy()
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=[target])

    categorical = [
        column for column in feature_columns
        if column in CATEGORICAL_COLUMNS
        or not pd.api.types.is_numeric_dtype(data[column])
    ]
    numeric = [column for column in feature_columns if column not in categorical]

    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric))

    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical))

    preprocessing = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regression", LinearRegression()),
    ])

    X = data[feature_columns]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "rows": len(data),
        "features": len(feature_columns),
    }

    return config, data, feature_columns, metrics


def create_histogram(series, title):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(series.dropna(), bins=25, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel("Значение целевого признака")
    ax.set_ylabel("Количество наблюдений")
    fig.tight_layout()

    image_buffer = io.BytesIO()
    fig.savefig(image_buffer, format="png", dpi=140)
    plt.close(fig)

    return base64.b64encode(image_buffer.getvalue()).decode("ascii")


def project_page(project_code):
    config, data, feature_columns, metrics = train_project_model(project_code)
    target = config["target"]

    features = [
        {
            "column": column,
            "name": FEATURE_NAMES.get(column, column),
            "kind": (
                "Категориальный"
                if column in CATEGORICAL_COLUMNS
                or not pd.api.types.is_numeric_dtype(data[column])
                else "Количественный"
            ),
        }
        for column in feature_columns
    ]

    chart = create_histogram(
        data[target],
        f"Распределение целевого признака: {target}",
    )

    return render_template(
        f"{project_code}/index.html",
        **config,
        metrics=metrics,
        features=features,
        chart=chart,
        target_mean=data[target].mean(),
        target_median=data[target].median(),
    )


@app.route("/")
def home():
    return render_template("index.html")


SECTIONS = {
    "iad": "Интеллектуальный анализ данных",
    "factors": "Факторы и гипотезы",
    "model": "Модель",
    "evaluation": "Оценка",
    "interpretation": "Интерпретация",
}


@app.route("/<project_code>")
def project_home(project_code):
    if project_code not in PROJECTS:
        abort(404)
    return redirect(url_for("project_section", project_code=project_code, section="iad"))


@app.route("/<project_code>/<section>")
def project_section(project_code, section):
    if project_code not in PROJECTS or section not in SECTIONS:
        abort(404)

    config, data, feature_columns, metrics = train_project_model(project_code)
    target = config["target"]
    features = [
        {
            "column": column,
            "name": FEATURE_NAMES.get(column, column),
            "kind": (
                "Категориальный"
                if column in CATEGORICAL_COLUMNS
                or not pd.api.types.is_numeric_dtype(data[column])
                else "Количественный"
            ),
        }
        for column in feature_columns
    ]
    chart = create_histogram(data[target], f"Распределение целевого признака: {target}")

    return render_template(
        "project_section.html",
        **config,
        project_code=project_code,
        section=section,
        section_title=SECTIONS[section],
        sections=SECTIONS,
        metrics=metrics,
        features=features,
        chart=chart,
        target_mean=data[target].mean(),
        target_median=data[target].median(),
    )

if __name__ == "__main__":
    app.run(debug=True)
