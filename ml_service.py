"""Сервис обучения, сохранения и инференса моделей ML (PHQ-9, INDFMPIR и DMDEDUC2)."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from db import DATA_FILE, FEATURE_META, get_connection, get_feature_categories

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CATEGORICAL_COLUMNS = [
    "RIAGENDR",
    "DMDEDUC2",
    "DMDMARTZ",
    "DMDHHSIZ",
    "SMQ020",
    "SMQ040",
    "FSDAD",
    "INQ300",
]

PROJECTS: Dict[str, Dict[str, Any]] = {
    "GT": {
        "code": "GT",
        "task_type": "regression",
        "target": "PHQ9_total",
        "target_name": "PHQ9_total — суммарный балл PHQ-9 (0–27)",
        "title": "Реализация Гареева",
        "subtitle": "Предсказание суммарного балла депрессии PHQ-9",
        "iteration_code": "GT_LINREG_V1",
        "features": [
            "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "DMDMARTZ", "INDFMPIR",
            "DMDHHSIZ", "average_sleep_hours", "SMQ020", "SMQ040",
            "ALQ121", "ALQ130", "ALQ142",
            "moderate_activity_min_week", "vigorous_activity_min_week",
            "sedentary_minutes", "FSDAD", "INQ300",
        ],
        "clip_range": (0.0, 27.0),
    },
    "VN": {
        "code": "VN",
        "task_type": "regression",
        "target": "INDFMPIR",
        "target_name": "INDFMPIR — отношение дохода семьи к уровню бедности (0–5)",
        "title": "Реализация Валитова",
        "subtitle": "Предсказание относительного показателя дохода семьи INDFMPIR",
        "iteration_code": "VN_LINREG_V1",
        "features": [
            "RIDAGEYR", "RIAGENDR", "DMDEDUC2", "DMDMARTZ", "DMDHHSIZ",
            "FSDAD", "INQ300", "average_sleep_hours",
            "moderate_activity_min_week", "vigorous_activity_min_week",
            "sedentary_minutes", "SMQ020", "SMQ040",
            "ALQ121", "ALQ130", "ALQ142", "PHQ9_total",
        ],
        "clip_range": (0.0, 5.0),
    },
    "EDU": {
        "code": "EDU",
        "task_type": "classification",
        "target": "DMDEDUC2",
        "target_name": "DMDEDUC2 — уровень образования участника (1–5)",
        "title": "Классификация образования",
        "subtitle": "Предсказание уровня образования (DMDEDUC2) логистической регрессией",
        "iteration_code": "EDU_LOGREG_V1",
        "features": [
            "RIDAGEYR", "RIAGENDR", "DMDMARTZ", "INDFMPIR",
            "DMDHHSIZ", "average_sleep_hours", "SMQ020", "SMQ040",
            "ALQ121", "ALQ130", "ALQ142",
            "moderate_activity_min_week", "vigorous_activity_min_week",
            "sedentary_minutes", "FSDAD", "INQ300",
        ],
    },
}

QUESTION_SPEC: Dict[str, Dict[str, Any]] = {
    "RIDAGEYR": {
        "question": "Укажите ваш возраст (в полных годах)",
        "hint": "От 18 до 80 (80 означает «80 лет и старше»).",
        "min": 18, "max": 80, "step": 1, "default": 35,
    },
    "RIAGENDR": {
        "question": "Укажите ваш пол",
        "hint": "Выберите вариант из списка.",
        "default": "1",
    },
    "DMDEDUC2": {
        "question": "Какой у вас уровень образования?",
        "hint": "По шкале NHANES от 1 до 5.",
        "default": "5",
    },
    "DMDMARTZ": {
        "question": "Каково ваше семейное положение?",
        "hint": "Выберите наиболее подходящий вариант.",
        "default": "1",
    },
    "INDFMPIR": {
        "question": "Отношение дохода семьи к уровню бедности (INDFMPIR)",
        "hint": "От 0.0 до 5.0 (1.0 ≈ черта бедности; 3.0 ≈ средний доход; 5.0 = в 5 раз выше черты бедности и более).",
        "min": 0.0, "max": 5.0, "step": 0.1, "default": 3.0,
    },
    "PHQ9_total": {
        "question": "Суммарный балл по опроснику депрессии PHQ-9",
        "hint": "От 0 до 27 (0–4 — минимальные симптомы, 5–9 — лёгкие, 10–14 — умеренные, 15+ — выраженные).",
        "min": 0, "max": 27, "step": 1, "default": 4,
    },
    "DMDHHSIZ": {
        "question": "Размер вашего домохозяйства (сколько человек живёт вместе)?",
        "hint": "Значение 7 означает «7 и более человек».",
        "default": "2",
    },
    "average_sleep_hours": {
        "question": "Средняя продолжительность сна в сутки (часов)",
        "hint": "С учётом будней и выходных (от 2 до 14 часов).",
        "min": 2.0, "max": 14.0, "step": 0.5, "default": 7.5,
    },
    "SMQ020": {
        "question": "Выкурили ли вы не менее 100 сигарет за всю жизнь?",
        "hint": "100 сигарет ≈ 5 пачек.",
        "default": "0",
    },
    "SMQ040": {
        "question": "Как часто вы курите в настоящее время?",
        "hint": "Если никогда не курили — выберите «В настоящее время не курит».",
        "default": "3",
    },
    "ALQ121": {
        "question": "Примерное число случаев употребления алкоголя за последний год",
        "hint": "От 0 (не употребляю) до 365 (ежедневно).",
        "min": 0, "max": 365, "step": 1, "default": 12,
    },
    "ALQ130": {
        "question": "Среднее число порций алкоголя за один день употребления",
        "hint": "От 0 до 15 (если не употребляете алкоголь, укажите 0).",
        "min": 0, "max": 15, "step": 1, "default": 1,
    },
    "ALQ142": {
        "question": "Число эпизодов интенсивного употребления алкоголя за год",
        "hint": "Случаи употребления 4–5+ порций за раз (от 0 до 365).",
        "min": 0, "max": 365, "step": 1, "default": 0,
    },
    "moderate_activity_min_week": {
        "question": "Умеренная физическая активность (минут в неделю)",
        "hint": "Быстрая ходьба, велосипед, плавание в спокойном темпе (0–6300 мин/нед).",
        "min": 0, "max": 6300, "step": 10, "default": 150,
    },
    "vigorous_activity_min_week": {
        "question": "Интенсивная физическая активность (минут в неделю)",
        "hint": "Бег, интенсивные тренировки, спортивные игры (0–6720 мин/нед).",
        "min": 0, "max": 6720, "step": 10, "default": 60,
    },
    "sedentary_minutes": {
        "question": "Сколько минут в день вы проводите сидя?",
        "hint": "Работа за компьютером, транспорт, отдых сидя (0–1440 мин/день).",
        "min": 0, "max": 1440, "step": 15, "default": 360,
    },
    "FSDAD": {
        "question": "Уровень продовольственной безопасности семьи",
        "hint": "От 1 (полная обеспеченность) до 4 (очень низкая).",
        "default": "1",
    },
    "INQ300": {
        "question": "Есть ли у вашей семьи сбережения свыше 5 000 долларов?",
        "hint": "Наличные, банковские вклады и ликвидные активы.",
        "default": "1",
    },
}

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def build_and_save_model(project_code: str) -> Dict[str, Any]:
    """Обучает модель (линейную или логистическую регрессию), сохраняет .joblib и записывает метаданные в БД."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config = PROJECTS[project_code]
    task_type = config["task_type"]
    target = config["target"]
    feature_columns = list(config["features"])

    df = pd.read_csv(DATA_FILE)
    data = df[feature_columns + [target]].copy()
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=[target])

    if task_type == "classification":
        data[target] = data[target].astype(int)

    categorical = [c for c in feature_columns if c in CATEGORICAL_COLUMNS]
    numeric = [c for c in feature_columns if c not in categorical]

    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    for col in categorical:
        data[col] = data[col].apply(
            lambda v: np.nan if pd.isna(v) else (str(int(v)) if isinstance(v, (int, float)) and float(v).is_integer() else str(v))
        )

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])

    if task_type == "classification":
        estimator = LogisticRegression(max_iter=1000, random_state=42)
    else:
        estimator = LinearRegression()

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("estimator", estimator),
    ])

    X = data[feature_columns]
    y = data[target]

    stratify_arg = y if task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    pipeline.fit(X_train, y_train)
    pred_train = pipeline.predict(X_train)
    pred_test = pipeline.predict(X_test)

    if task_type == "classification":
        train_metrics = {
            "ACCURACY": float(accuracy_score(y_train, pred_train)),
            "F1_MACRO": float(f1_score(y_train, pred_train, average="macro", zero_division=0)),
            "PRECISION_MACRO": float(precision_score(y_train, pred_train, average="macro", zero_division=0)),
            "RECALL_MACRO": float(recall_score(y_train, pred_train, average="macro", zero_division=0)),
        }
        test_metrics = {
            "ACCURACY": float(accuracy_score(y_test, pred_test)),
            "F1_MACRO": float(f1_score(y_test, pred_test, average="macro", zero_division=0)),
            "PRECISION_MACRO": float(precision_score(y_test, pred_test, average="macro", zero_division=0)),
            "RECALL_MACRO": float(recall_score(y_test, pred_test, average="macro", zero_division=0)),
        }
        metrics = {
            "task_type": "classification",
            "train": train_metrics,
            "test": test_metrics,
            "accuracy": test_metrics["ACCURACY"],
            "f1_macro": test_metrics["F1_MACRO"],
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "rows": int(len(data)),
            "features": int(len(feature_columns)),
            "target_mean": float(y.mean()),
            "target_median": float(y.median()),
            "target_mode": int(y.mode().iloc[0]),
        }
        model_rel_path = f"models/{project_code}_logistic_regression.joblib"
    else:
        metrics = {
            "task_type": "regression",
            "train": {
                "MAE": float(mean_absolute_error(y_train, pred_train)),
                "MSE": float(mean_squared_error(y_train, pred_train)),
                "RMSE": float(mean_squared_error(y_train, pred_train) ** 0.5),
                "R2": float(r2_score(y_train, pred_train)),
            },
            "test": {
                "MAE": float(mean_absolute_error(y_test, pred_test)),
                "MSE": float(mean_squared_error(y_test, pred_test)),
                "RMSE": float(mean_squared_error(y_test, pred_test) ** 0.5),
                "R2": float(r2_score(y_test, pred_test)),
            },
            "mae": float(mean_absolute_error(y_test, pred_test)),
            "rmse": float(mean_squared_error(y_test, pred_test) ** 0.5),
            "r2": float(r2_score(y_test, pred_test)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "rows": int(len(data)),
            "features": int(len(feature_columns)),
            "target_mean": float(y.mean()),
            "target_median": float(y.median()),
        }
        model_rel_path = f"models/{project_code}_linear_regression.joblib"

    model_abs_path = BASE_DIR / model_rel_path
    joblib.dump(pipeline, model_abs_path)

    model_id = _save_model_to_db(
        project_code=project_code,
        config=config,
        pipeline=pipeline,
        numeric=numeric,
        categorical=categorical,
        metrics=metrics,
        model_rel_path=model_rel_path,
    )

    bundle = {
        "model_id": model_id,
        "pipeline": pipeline,
        "config": config,
        "metrics": metrics,
        "feature_columns": feature_columns,
        "numeric": numeric,
        "categorical": categorical,
        "data": data,
    }
    _MODEL_CACHE[project_code] = bundle
    return bundle


def _save_model_to_db(
    project_code: str,
    config: Dict[str, Any],
    pipeline: Pipeline,
    numeric: List[str],
    categorical: List[str],
    metrics: Dict[str, Any],
    model_rel_path: str,
) -> int:
    task_type = config["task_type"]

    with get_connection() as conn:
        cur = conn.cursor()

        task_row = cur.execute(
            'SELECT z."id_задачи" FROM "ЗАДАЧА_ЗМО" z '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'WHERE p."код_признака" = ?',
            (config["target"],),
        ).fetchone()
        if not task_row:
            raise RuntimeError(f"Задача ЗМО для таргета {config['target']} не найдена в БД.")
        task_id = task_row["id_задачи"]

        existing_model = cur.execute(
            'SELECT "id_модели" FROM "МОДЕЛЬ" WHERE "код_итерации" = ?',
            (config["iteration_code"],),
        ).fetchone()

        if task_type == "classification":
            algorithm_name = "LogisticRegression (Multinomial)"
            train_method = "L-BFGS (sklearn.linear_model.LogisticRegression)"
            hyperparams = json.dumps({"max_iter": 1000, "test_size": 0.2, "random_state": 42, "stratify": True})
        else:
            algorithm_name = "LinearRegression (OLS)"
            train_method = "Ordinary Least Squares (sklearn.linear_model.LinearRegression)"
            hyperparams = json.dumps({"fit_intercept": True, "test_size": 0.2, "random_state": 42})

        if existing_model:
            model_id = existing_model["id_модели"]
            cur.execute(
                'UPDATE "МОДЕЛЬ" SET "путь_файла_модели" = ?, "алгоритм" = ?, "метод_обучения" = ?, '
                '"гиперпараметры_json" = ?, "активна" = 1, "дата_обучения" = datetime("now") WHERE "id_модели" = ?',
                (model_rel_path, algorithm_name, train_method, hyperparams, model_id),
            )
            cur.execute('DELETE FROM "ОЦЕНКА_МОДЕЛИ" WHERE "id_модели" = ?', (model_id,))
            cur.execute('DELETE FROM "ПРИЗНАКИ_МОДЕЛИ" WHERE "id_модели" = ?', (model_id,))
            cur.execute('DELETE FROM "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" WHERE "id_модели" = ?', (model_id,))
        else:
            cur.execute(
                'INSERT INTO "МОДЕЛЬ" '
                '("id_задачи", "код_итерации", "алгоритм", "метод_обучения", "гиперпараметры_json", '
                '"доля_обучающей_выборки", "доля_валидационной_выборки", "доля_тестовой_выборки", '
                '"зерно_генератора", "путь_файла_модели", "активна") '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)',
                (
                    task_id,
                    config["iteration_code"],
                    algorithm_name,
                    train_method,
                    hyperparams,
                    0.8,
                    0.0,
                    0.2,
                    42,
                    model_rel_path,
                ),
            )
            model_id = cur.lastrowid

        # ОЦЕНКА_МОДЕЛИ
        metric_map = {
            r["код_метрики"]: r["id_метрики"]
            for r in cur.execute('SELECT "id_метрики", "код_метрики" FROM "СПРАВОЧНИК_МЕТРИК"')
        }
        for split_name in ("train", "test"):
            for m_code, m_val in metrics[split_name].items():
                if m_code in metric_map:
                    cur.execute(
                        'INSERT INTO "ОЦЕНКА_МОДЕЛИ" ("id_модели", "id_метрики", "выборка", "значение") '
                        'VALUES (?, ?, ?, ?)',
                        (model_id, metric_map[m_code], split_name, float(m_val)),
                    )

        # ПРИЗНАКИ_МОДЕЛИ
        feat_map = {
            r["код_признака"]: r["id_признака"]
            for r in cur.execute('SELECT "id_признака", "код_признака" FROM "ПРИЗНАК"')
        }
        for col in numeric:
            cur.execute(
                'INSERT INTO "ПРИЗНАКИ_МОДЕЛИ" ("id_модели", "id_признака", "способ_кодирования", "заполнение_пропусков") '
                'VALUES (?, ?, ?, ?)',
                (model_id, feat_map[col], "StandardScaler", "median"),
            )
        for col in categorical:
            cur.execute(
                'INSERT INTO "ПРИЗНАКИ_МОДЕЛИ" ("id_модели", "id_признака", "способ_кодирования", "заполнение_пропусков") '
                'VALUES (?, ?, ?, ?)',
                (model_id, feat_map[col], "OneHotEncoder", "most_frequent"),
            )

        # ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ
        cat_val_map = {
            (r["id_признака"], str(r["код_значения"])): r["id_значения_справочника"]
            for r in cur.execute(
                'SELECT "id_значения_справочника", "id_признака", "код_значения" FROM "ЗНАЧЕНИЕ_КАТЕГОРИИ"'
            )
        }
        est = pipeline.named_steps["estimator"]
        pre = pipeline.named_steps["preprocessing"]

        if est.coef_.ndim == 2:
            # Для многоклассовой логистической регрессии:
            # коэффициент_веса = вес для старшего класса (уровень 5),
            # важность_признака = среднее |w| по всем классам.
            coefs = est.coef_[-1]
            importances = np.mean(np.abs(est.coef_), axis=0)
            bias = float(est.intercept_[-1])
        else:
            coefs = est.coef_
            importances = np.abs(est.coef_)
            bias = float(est.intercept_)

        idx = 0
        for col in numeric:
            w = float(coefs[idx])
            imp = float(importances[idx])
            idx += 1
            cur.execute(
                'INSERT INTO "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" '
                '("id_модели", "id_признака", "id_значения_справочника", "коэффициент_веса", "свободный_член_bias", "важность_признака") '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (model_id, feat_map[col], None, w, bias, imp),
            )

        ohe = pre.named_transformers_["categorical"].named_steps["encoder"]
        for col, cats in zip(categorical, ohe.categories_):
            fid = feat_map[col]
            for cat_code in cats:
                w = float(coefs[idx])
                imp = float(importances[idx])
                idx += 1
                cat_id = cat_val_map.get((fid, str(cat_code)))
                cur.execute(
                    'INSERT INTO "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" '
                    '("id_модели", "id_признака", "id_значения_справочника", "коэффициент_веса", "свободный_член_bias", "важность_признака") '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    (model_id, fid, cat_id, w, bias, imp),
                )

        conn.commit()
    return model_id


def get_project_bundle(project_code: str) -> Dict[str, Any]:
    if project_code in _MODEL_CACHE:
        return _MODEL_CACHE[project_code]
    return build_and_save_model(project_code)


def get_test_questions(project_code: str) -> List[Dict[str, Any]]:
    """Формирует список вопросов теста на основе признаков задачи и справочника категорий из БД."""
    config = PROJECTS[project_code]
    questions = []
    for idx, col in enumerate(config["features"], start=1):
        meta = FEATURE_META.get(col, {"name": col, "type": "numeric", "description": col})
        spec = QUESTION_SPEC.get(col, {})
        is_cat = col in CATEGORICAL_COLUMNS
        q = {
            "number": idx,
            "column": col,
            "name": meta["name"],
            "question": spec.get("question", meta["name"]),
            "hint": spec.get("hint", meta["description"]),
            "kind": "categorical" if is_cat else "numeric",
            "default": spec.get("default", ""),
        }
        if is_cat:
            q["options"] = get_feature_categories(col)
        else:
            q["min"] = spec.get("min", 0)
            q["max"] = spec.get("max", 1000)
            q["step"] = spec.get("step", "any")
        questions.append(q)
    return questions


def interpret_prediction(project_code: str, value: float) -> Dict[str, str]:
    if project_code == "GT":
        if value < 5:
            level = "Минимальные или отсутствующие симптомы (0–4)"
            css = "level-low"
            note = "Прогнозируемый балл находится в пределах нормы по шкале PHQ-9."
        elif value < 10:
            level = "Лёгкие симптомы депрессии (5–9)"
            css = "level-mild"
            note = "Рекомендуется обратить внимание на режим сна, нагрузку и общее самочувствие."
        elif value < 15:
            level = "Умеренные симптомы депрессии (10–14)"
            css = "level-moderate"
            note = "При наличии реальных жалоб целесообразно проконсультироваться со специалистом."
        elif value < 20:
            level = "Умеренно тяжёлые симптомы (15–19)"
            css = "level-high"
            note = "Выраженный прогнозируемый уровень по скрининговой шкале PHQ-9."
        else:
            level = "Тяжёлые симптомы (20–27)"
            css = "level-severe"
            note = "Высокий прогнозируемый уровень по шкале PHQ-9."
        return {
            "level": level,
            "css": css,
            "note": note + " Модель носит учебный характер и не заменяет медицинскую диагностику.",
        }

    if project_code == "VN":
        if value < 1.0:
            level = "Ниже официального уровня бедности (< 1.0)"
            css = "level-severe"
            note = "Доход семьи оценивается ниже федеральной черты бедности США (по методологии NHANES)."
        elif value < 2.0:
            level = "Низкий уровень достатка (1.0 – 1.99)"
            css = "level-moderate"
            note = "Доход находится в пределах 1–2 прожиточных минимумов."
        elif value < 3.5:
            level = "Средний уровень достатка (2.0 – 3.49)"
            css = "level-mild"
            note = "Доход превышает уровень бедности примерно в 2–3.5 раза."
        elif value < 5.0:
            level = "Достаток выше среднего (3.5 – 4.99)"
            css = "level-low"
            note = "Высокий относительный уровень дохода семьи."
        else:
            level = "Высокий достаток (5.0 и выше)"
            css = "level-low"
            note = "Максимальная категория шкалы INDFMPIR (в NHANES значения ≥ 5 ограничены сверху)."
        return {
            "level": level,
            "css": css,
            "note": note,
        }

    # Классификация DMDEDUC2 (1–5)
    cls_int = int(round(value))
    edu_notes = {
        1: ("Уровень 1 · Ниже 9 класса", "level-severe", "Модель отнесла профиль к категории начального / неполного основного образования (менее 9 классов)."),
        2: ("Уровень 2 · 9–11 классы (без диплома)", "level-moderate", "Модель отнесла профиль к категории неполного среднего образования (9–11 классы без аттестата)."),
        3: ("Уровень 3 · Средняя школа / GED", "level-mild", "Модель отнесла профиль к категории законченного среднего общего образования (школа / GED)."),
        4: ("Уровень 4 · Неполное высшее / колледж (Associate)", "level-low", "Модель отнесла профиль к категории среднего профессионального или неполного высшего образования."),
        5: ("Уровень 5 · Высшее образование (бакалавриат и выше)", "level-low", "Модель отнесла профиль к категории высшего образования (степень бакалавра и выше)."),
    }
    level, css, note = edu_notes.get(cls_int, (f"Уровень {cls_int}", "level-mild", ""))
    return {
        "level": level,
        "css": css,
        "note": note,
    }


def predict_from_form(project_code: str, form_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Валидирует ответы теста, выполняет прогноз и возвращает результат."""
    bundle = get_project_bundle(project_code)
    config = bundle["config"]
    task_type = config["task_type"]
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    for col in bundle["feature_columns"]:
        raw = str(form_data.get(col, "")).strip()
        if raw == "":
            errors.append(f"Не заполнено поле «{FEATURE_META.get(col, {}).get('name', col)}» ({col}).")
            continue
        if col in bundle["categorical"]:
            valid_codes = {o["code"] for o in get_feature_categories(col)}
            if valid_codes and raw not in valid_codes:
                errors.append(f"Недопустимое значение для поля «{FEATURE_META.get(col, {}).get('name', col)}».")
                continue
            cleaned[col] = raw
        else:
            try:
                val = float(raw.replace(",", "."))
            except ValueError:
                errors.append(f"Поле «{FEATURE_META.get(col, {}).get('name', col)}» должно быть числом.")
                continue
            spec = QUESTION_SPEC.get(col, {})
            if "min" in spec and val < spec["min"]:
                errors.append(f"Значение поля «{FEATURE_META.get(col, {}).get('name', col)}» не может быть меньше {spec['min']}.")
                continue
            if "max" in spec and val > spec["max"]:
                errors.append(f"Значение поля «{FEATURE_META.get(col, {}).get('name', col)}» не может быть больше {spec['max']}.")
                continue
            cleaned[col] = val

    if errors:
        return {}, errors

    X_row = pd.DataFrame([cleaned], columns=bundle["feature_columns"])
    t0 = time.perf_counter()

    if task_type == "classification":
        pred_cls = int(bundle["pipeline"].predict(X_row)[0])
        proba_arr = bundle["pipeline"].predict_proba(X_row)[0]
        classes = [int(c) for c in bundle["pipeline"].named_steps["estimator"].classes_]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cat_labels = {
            str(code): label
            for code, label, _ in FEATURE_META.get(config["target"], {}).get("categories", [])
        }
        probabilities = {str(c): round(float(p), 4) for c, p in zip(classes, proba_arr)}
        class_probs = [
            {
                "code": c,
                "label": cat_labels.get(str(c), f"Уровень {c}"),
                "prob": float(p),
                "pct": round(float(p) * 100, 1),
                "is_top": (c == pred_cls),
            }
            for c, p in zip(classes, proba_arr)
        ]

        result = {
            "model_id": bundle["model_id"],
            "task_type": "classification",
            "raw_prediction": pred_cls,
            "prediction": pred_cls,
            "predicted_label": cat_labels.get(str(pred_cls), f"Уровень {pred_cls}"),
            "probabilities": probabilities,
            "class_probs": class_probs,
            "elapsed_ms": round(elapsed_ms, 3),
            "interpretation": interpret_prediction(project_code, pred_cls),
            "cleaned_inputs": cleaned,
        }
        return result, []

    raw_pred = float(bundle["pipeline"].predict(X_row)[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    low, high = config["clip_range"]
    clipped_pred = float(np.clip(raw_pred, low, high))

    result = {
        "model_id": bundle["model_id"],
        "task_type": "regression",
        "raw_prediction": round(raw_pred, 3),
        "prediction": round(clipped_pred, 2),
        "probabilities": None,
        "elapsed_ms": round(elapsed_ms, 3),
        "interpretation": interpret_prediction(project_code, clipped_pred),
        "cleaned_inputs": cleaned,
    }
    return result, []