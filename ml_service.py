"""Сервис обучения, сохранения, переобучения и инференса моделей ML (PHQ-9, INDFMPIR и DMDEDUC2)."""

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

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

ALGORITHMS_BY_TASK = {
    "regression": [
        ("linear", "Линейная регрессия (LinearRegression)"),
    ],
    "classification": [
        ("logreg", "Логистическая регрессия (LogisticRegression)"),
    ],
}

SCALERS: Dict[str, Tuple[str, str]] = {
    "standard": ("StandardScaler", "StandardScaler (Z-стандартизация)"),
    "minmax": ("MinMaxScaler", "MinMaxScaler (нормализация [0, 1])"),
    "robust": ("RobustScaler", "RobustScaler (устойчивое к выбросам)"),
    "none": ("None", "Без масштабирования"),
}

DEFAULT_SCALER_BY_TASK = {
    "regression": "standard",
    "classification": "minmax",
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
_MODEL_ID_CACHE: Dict[int, Dict[str, Any]] = {}


def _wilson_ci95(p: float, n: int) -> Tuple[float, float]:
    """95% доверительный интервал Уилсона для доли/вероятности."""
    if n <= 0:
        return 0.0, 1.0
    z = 1.96
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _normalize_scaler_key(scaler_key: Optional[str], task_type: str) -> str:
    if not scaler_key:
        return DEFAULT_SCALER_BY_TASK.get(task_type, "standard")
    s = str(scaler_key).strip().lower()
    mapping = {
        "standard": "standard",
        "standardscaler": "standard",
        "minmax": "minmax",
        "minmaxscaler": "minmax",
        "robust": "robust",
        "robustscaler": "robust",
        "none": "none",
    }
    return mapping.get(s, DEFAULT_SCALER_BY_TASK.get(task_type, "standard"))


def _make_scaler(scaler_key: str):
    if scaler_key == "minmax":
        return MinMaxScaler()
    if scaler_key == "robust":
        return RobustScaler()
    if scaler_key == "none":
        return None
    return StandardScaler()


def _prepare_dataset(target: str, feature_columns: List[str], task_type: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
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
    return data, numeric, categorical


def _build_preprocessor(numeric: List[str], categorical: List[str], scaler_key: str = "standard") -> ColumnTransformer:
    transformers = []
    if numeric:
        num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        scaler_obj = _make_scaler(scaler_key)
        if scaler_obj is not None:
            num_steps.append(("scaler", scaler_obj))
        transformers.append(("numeric", Pipeline(num_steps), numeric))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers)


def _compute_metrics(
    task_type: str,
    y_train,
    pred_train,
    y_test,
    pred_test,
    data_len: int,
    feat_len: int,
    y_all: pd.Series,
    target_col: str = "",
) -> Dict[str, Any]:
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
        classes = sorted(int(c) for c in np.unique(np.concatenate([np.asarray(y_test), np.asarray(pred_test)])))
        cm = confusion_matrix(y_test, pred_test, labels=classes)
        cat_labels_map = {
            int(code): label
            for code, label, _ in FEATURE_META.get(target_col, {}).get("categories", [])
        }
        class_labels = [f"{c}: {cat_labels_map.get(c, f'Класс {c}')}" for c in classes]
        acc_ci_low, acc_ci_high = _wilson_ci95(test_metrics["ACCURACY"], len(y_test))
        return {
            "task_type": "classification",
            "train": train_metrics,
            "test": test_metrics,
            "accuracy": test_metrics["ACCURACY"],
            "f1_macro": test_metrics["F1_MACRO"],
            "acc_ci95_low": round(acc_ci_low, 4),
            "acc_ci95_high": round(acc_ci_high, 4),
            "confusion_matrix": cm.tolist(),
            "classes": classes,
            "class_labels": class_labels,
            "train_size": int(len(y_train)),
            "test_size": int(len(y_test)),
            "rows": int(data_len),
            "features": int(feat_len),
            "target_mean": float(y_all.mean()),
            "target_median": float(y_all.median()),
            "target_mode": int(y_all.mode().iloc[0]),
        }

    residuals = np.asarray(y_test, dtype=float) - np.asarray(pred_test, dtype=float)
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
    ci95_half_width = float(1.96 * residual_std)

    return {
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
        "residual_std": round(residual_std, 4),
        "ci95_half_width": round(ci95_half_width, 4),
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "rows": int(data_len),
        "features": int(feat_len),
        "target_mean": float(y_all.mean()),
        "target_median": float(y_all.median()),
    }


def _extract_feature_weights(pipeline: Pipeline, numeric: List[str], categorical: List[str]) -> Tuple[List[float], List[float], float]:
    """Извлекает (coefs, importances, bias) для линейных и логистических моделей."""
    est = pipeline.named_steps["estimator"]
    pre = pipeline.named_steps["preprocessing"]

    total_out = len(numeric)
    if categorical and "categorical" in pre.named_transformers_:
        ohe = pre.named_transformers_["categorical"].named_steps["encoder"]
        total_out += sum(len(cats) for cats in ohe.categories_)

    if hasattr(est, "coef_"):
        coef_arr = np.asarray(est.coef_)
        if coef_arr.ndim == 2:
            coefs = coef_arr[-1].tolist()
            importances = np.mean(np.abs(coef_arr), axis=0).tolist()
            bias = float(np.asarray(est.intercept_)[-1]) if np.ndim(est.intercept_) > 0 else float(est.intercept_)
        else:
            coefs = coef_arr.ravel().tolist()
            importances = np.abs(coef_arr.ravel()).tolist()
            bias = float(np.asarray(est.intercept_).ravel()[0]) if np.ndim(est.intercept_) > 0 else float(est.intercept_)
        return coefs, importances, bias

    return [0.0] * total_out, [0.0] * total_out, 0.0


def _build_bundle_meta(
    test_size: float,
    random_state: int,
    scaler_key: str,
    hyperparams: Dict[str, Any],
    trained_at: str = "",
    train_method: str = "",
) -> Dict[str, Any]:
    test_pct = round(float(test_size) * 100, 1)
    train_pct = round(100.0 - test_pct, 1)
    if test_pct.is_integer():
        test_pct = int(test_pct)
    if train_pct.is_integer():
        train_pct = int(train_pct)
    scaler_short, scaler_label = SCALERS.get(scaler_key, SCALERS["standard"])
    return {
        "test_size": float(test_size),
        "test_pct": test_pct,
        "train_pct": train_pct,
        "random_state": int(random_state),
        "scaler_key": scaler_key,
        "scaler_short": scaler_short,
        "scaler_label": scaler_label,
        "hyperparams": hyperparams,
        "trained_at": trained_at,
        "train_method": train_method,
        "dataset_name": "NHANES 2021–2023 (model_dataset.csv)",
    }


def _dump_pipeline(pipeline: Pipeline, abs_path: Path) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "sklearn_version": sklearn.__version__}, abs_path)


def _rebuild_pipeline_from_hyperparams(
    task_type: str,
    numeric: List[str],
    categorical: List[str],
    hyperparams: Dict[str, Any],
    random_state: int,
) -> Tuple[Pipeline, str]:
    """Воссоздаёт Pipeline с текущим scikit-learn по сохранённым гиперпараметрам."""
    scaler_key = _normalize_scaler_key(hyperparams.get("scaler"), task_type)
    preprocessing = _build_preprocessor(numeric, categorical, scaler_key=scaler_key)

    if task_type == "classification":
        c_val = float(hyperparams.get("C", 1.0))
        max_iter = int(hyperparams.get("max_iter", 1000))
        cw = hyperparams.get("class_weight", None)
        if cw not in (None, "balanced"):
            cw = None
        estimator = LogisticRegression(
            C=c_val,
            max_iter=max_iter,
            class_weight=cw,
            random_state=random_state,
        )
    else:
        fit_intercept = bool(hyperparams.get("fit_intercept", True))
        positive = bool(hyperparams.get("positive", False))
        estimator = LinearRegression(fit_intercept=fit_intercept, positive=positive)

    pipe = Pipeline([
        ("preprocessing", preprocessing),
        ("estimator", estimator),
    ])
    return pipe, scaler_key


def build_and_save_model(project_code: str) -> Dict[str, Any]:
    """Обучает базовую модель (линейную или логистическую регрессию), сохраняет .joblib и записывает в БД."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config = PROJECTS[project_code]
    task_type = config["task_type"]
    target = config["target"]
    feature_columns = list(config["features"])
    scaler_key = DEFAULT_SCALER_BY_TASK[task_type]

    data, numeric, categorical = _prepare_dataset(target, feature_columns, task_type)
    preprocessing = _build_preprocessor(numeric, categorical, scaler_key=scaler_key)

    if task_type == "classification":
        estimator = LogisticRegression(C=1.0, max_iter=1000, class_weight=None, random_state=42)
        algorithm_name = "LogisticRegression (C=1.0, cw=none)"
        train_method = f"L-BFGS (LogisticRegression, scaler={SCALERS[scaler_key][0]})"
        hyperparams = {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": None,
            "scaler": scaler_key,
            "test_size": 0.2,
            "random_state": 42,
            "stratify": True,
        }
        model_rel_path = f"models/{project_code}_logistic_regression.joblib"
    else:
        estimator = LinearRegression(fit_intercept=True, positive=False)
        algorithm_name = "LinearRegression (OLS)"
        train_method = f"OLS (LinearRegression, scaler={SCALERS[scaler_key][0]})"
        hyperparams = {
            "fit_intercept": True,
            "positive": False,
            "scaler": scaler_key,
            "test_size": 0.2,
            "random_state": 42,
        }
        model_rel_path = f"models/{project_code}_linear_regression.joblib"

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

    metrics = _compute_metrics(
        task_type, y_train, pred_train, y_test, pred_test, len(data), len(feature_columns), y, target_col=target
    )
    _dump_pipeline(pipeline, BASE_DIR / model_rel_path)

    model_id = _save_model_to_db(
        project_code=project_code,
        config=config,
        pipeline=pipeline,
        numeric=numeric,
        categorical=categorical,
        metrics=metrics,
        model_rel_path=model_rel_path,
        iteration_code=config["iteration_code"],
        algorithm_name=algorithm_name,
        train_method=train_method,
        hyperparams=hyperparams,
        scaler_key=scaler_key,
        test_size=0.2,
        random_state=42,
        set_active=True,
    )

    bundle = {
        "model_id": model_id,
        "iteration_code": config["iteration_code"],
        "algorithm_name": algorithm_name,
        "pipeline": pipeline,
        "config": config,
        "metrics": metrics,
        "meta": _build_bundle_meta(0.2, 42, scaler_key, hyperparams, datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"), train_method),
        "feature_columns": feature_columns,
        "numeric": numeric,
        "categorical": categorical,
        "data": data,
        "y_train": y_train.to_numpy(),
        "pred_train": np.asarray(pred_train),
        "y_test": y_test.to_numpy(),
        "pred_test": np.asarray(pred_test),
    }
    _MODEL_CACHE[project_code] = bundle
    _MODEL_ID_CACHE[model_id] = bundle
    return bundle


def _save_model_to_db(
    project_code: str,
    config: Dict[str, Any],
    pipeline: Pipeline,
    numeric: List[str],
    categorical: List[str],
    metrics: Dict[str, Any],
    model_rel_path: str,
    iteration_code: str,
    algorithm_name: str,
    train_method: str,
    hyperparams: Dict[str, Any],
    scaler_key: str = "standard",
    test_size: float = 0.2,
    random_state: int = 42,
    set_active: bool = True,
) -> int:
    scaler_short = SCALERS.get(scaler_key, SCALERS["standard"])[0]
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

        if set_active:
            cur.execute('UPDATE "МОДЕЛЬ" SET "активна" = 0 WHERE "id_задачи" = ?', (task_id,))

        existing_model = cur.execute(
            'SELECT "id_модели" FROM "МОДЕЛЬ" WHERE "код_итерации" = ?',
            (iteration_code,),
        ).fetchone()

        hyperparams_str = json.dumps(hyperparams, ensure_ascii=False)
        train_share = round(1.0 - float(test_size), 4)
        active_flag = 1 if set_active else 0

        if existing_model:
            model_id = existing_model["id_модели"]
            cur.execute(
                'UPDATE "МОДЕЛЬ" SET "путь_файла_модели" = ?, "алгоритм" = ?, "метод_обучения" = ?, '
                '"гиперпараметры_json" = ?, "доля_обучающей_выборки" = ?, "доля_тестовой_выборки" = ?, '
                '"зерно_генератора" = ?, "активна" = ?, "дата_обучения" = datetime("now") WHERE "id_модели" = ?',
                (model_rel_path, algorithm_name, train_method, hyperparams_str, train_share, float(test_size), int(random_state), active_flag, model_id),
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
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    task_id,
                    iteration_code,
                    algorithm_name,
                    train_method,
                    hyperparams_str,
                    train_share,
                    0.0,
                    float(test_size),
                    int(random_state),
                    model_rel_path,
                    active_flag,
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
            if col in feat_map:
                cur.execute(
                    'INSERT INTO "ПРИЗНАКИ_МОДЕЛИ" ("id_модели", "id_признака", "способ_кодирования", "заполнение_пропусков") '
                    'VALUES (?, ?, ?, ?)',
                    (model_id, feat_map[col], scaler_short, "median"),
                )
        for col in categorical:
            if col in feat_map:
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
        coefs, importances, bias = _extract_feature_weights(pipeline, numeric, categorical)
        pre = pipeline.named_steps["preprocessing"]

        idx = 0
        for col in numeric:
            if idx < len(coefs) and col in feat_map:
                cur.execute(
                    'INSERT INTO "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" '
                    '("id_модели", "id_признака", "id_значения_справочника", "коэффициент_веса", "свободный_член_bias", "важность_признака") '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    (model_id, feat_map[col], None, float(coefs[idx]), bias, float(importances[idx])),
                )
            idx += 1

        if categorical and "categorical" in pre.named_transformers_:
            ohe = pre.named_transformers_["categorical"].named_steps["encoder"]
            for col, cats in zip(categorical, ohe.categories_):
                fid = feat_map.get(col)
                for cat_code in cats:
                    if idx < len(coefs) and fid is not None:
                        cat_id = cat_val_map.get((fid, str(cat_code)))
                        cur.execute(
                            'INSERT INTO "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" '
                            '("id_модели", "id_признака", "id_значения_справочника", "коэффициент_веса", "свободный_член_bias", "важность_признака") '
                            'VALUES (?, ?, ?, ?, ?, ?)',
                            (model_id, fid, cat_id, float(coefs[idx]), bias, float(importances[idx])),
                        )
                    idx += 1

        conn.commit()
    return model_id


def _load_bundle_from_model_row(project_code: str, row: Any) -> Optional[Dict[str, Any]]:
    """Загружает модель из .joblib; при несовместимости версий scikit-learn автоматически переобучает и пересохраняет её."""
    rel_path = row["путь_файла_модели"]
    if not rel_path:
        return None
    abs_path = BASE_DIR / rel_path

    config = PROJECTS[project_code]
    task_type = config["task_type"]
    target = config["target"]

    with get_connection() as conn:
        feat_rows = conn.execute(
            'SELECT p."код_признака", pm."способ_кодирования" FROM "ПРИЗНАКИ_МОДЕЛИ" pm '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = pm."id_признака" '
            'WHERE pm."id_модели" = ?',
            (row["id_модели"],),
        ).fetchall()
    stored_feats = [r["код_признака"] for r in feat_rows]
    feature_columns = [c for c in config["features"] if c in stored_feats] if stored_feats else list(config["features"])

    try:
        hyperparams = json.loads(row["гиперпараметры_json"] or "{}")
    except Exception:
        hyperparams = {}

    db_scaler_hint = hyperparams.get("scaler")
    if not db_scaler_hint:
        for r in feat_rows:
            if r["код_признака"] not in CATEGORICAL_COLUMNS and r["способ_кодирования"]:
                db_scaler_hint = r["способ_кодирования"]
                break
    scaler_key = _normalize_scaler_key(db_scaler_hint, task_type)

    data, numeric, categorical = _prepare_dataset(target, feature_columns, task_type)
    X = data[feature_columns]
    y = data[target]
    test_size = float(row["доля_тестовой_выборки"] or 0.2)
    random_state = int(row["зерно_генератора"] if row["зерно_генератора"] is not None else 42)
    stratify_arg = y if task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )

    pipeline = None
    needs_rebuild = False

    if abs_path.exists():
        try:
            loaded = joblib.load(abs_path)
            if isinstance(loaded, dict) and "pipeline" in loaded:
                if loaded.get("sklearn_version") != sklearn.__version__:
                    needs_rebuild = True
                else:
                    pipeline = loaded["pipeline"]
            else:
                pipeline = loaded
            if pipeline is not None and not needs_rebuild:
                pred_train = pipeline.predict(X_train)
                pred_test = pipeline.predict(X_test)
        except Exception:
            needs_rebuild = True
            pipeline = None
    else:
        needs_rebuild = True

    if needs_rebuild or pipeline is None:
        pipeline, scaler_key = _rebuild_pipeline_from_hyperparams(
            task_type=task_type,
            numeric=numeric,
            categorical=categorical,
            hyperparams=hyperparams,
            random_state=random_state,
        )
        pipeline.fit(X_train, y_train)
        pred_train = pipeline.predict(X_train)
        pred_test = pipeline.predict(X_test)
        _dump_pipeline(pipeline, abs_path)

    metrics = _compute_metrics(
        task_type, y_train, pred_train, y_test, pred_test, len(data), len(feature_columns), y, target_col=target
    )

    return {
        "model_id": row["id_модели"],
        "iteration_code": row["код_итерации"],
        "algorithm_name": row["алгоритм"],
        "pipeline": pipeline,
        "config": config,
        "metrics": metrics,
        "meta": _build_bundle_meta(
            test_size=test_size,
            random_state=random_state,
            scaler_key=scaler_key,
            hyperparams=hyperparams,
            trained_at=row["дата_обучения"] or "",
            train_method=row["метод_обучения"] or "",
        ),
        "feature_columns": feature_columns,
        "numeric": numeric,
        "categorical": categorical,
        "data": data,
        "y_train": y_train.to_numpy(),
        "pred_train": np.asarray(pred_train),
        "y_test": y_test.to_numpy(),
        "pred_test": np.asarray(pred_test),
    }


def get_project_bundle(project_code: str, model_id: Optional[int] = None) -> Dict[str, Any]:
    """Возвращает диагностический бандл для указанной модели из БД (или для активной модели задачи)."""
    config = PROJECTS[project_code]

    if model_id is not None:
        if model_id in _MODEL_ID_CACHE:
            cached = _MODEL_ID_CACHE[model_id]
            if cached["config"]["code"] == project_code:
                return cached
        with get_connection() as conn:
            row = conn.execute(
                'SELECT m.* FROM "МОДЕЛЬ" m '
                'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
                'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
                'WHERE m."id_модели" = ? AND p."код_признака" = ?',
                (model_id, config["target"]),
            ).fetchone()
        if row:
            bundle = _load_bundle_from_model_row(project_code, row)
            if bundle is not None:
                _MODEL_ID_CACHE[model_id] = bundle
                return bundle

    if project_code in _MODEL_CACHE:
        return _MODEL_CACHE[project_code]

    with get_connection() as conn:
        active_row = conn.execute(
            'SELECT m.* FROM "МОДЕЛЬ" m '
            'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'WHERE p."код_признака" = ? AND m."активна" = 1 '
            'ORDER BY m."id_модели" DESC LIMIT 1',
            (config["target"],),
        ).fetchone()

    if active_row:
        try:
            bundle = _load_bundle_from_model_row(project_code, active_row)
            if bundle is not None:
                _MODEL_CACHE[project_code] = bundle
                _MODEL_ID_CACHE[bundle["model_id"]] = bundle
                return bundle
        except Exception:
            pass

    return build_and_save_model(project_code)


def train_custom_model(
    project_code: str,
    target_threshold: Optional[float] = None,
    secondary_threshold: Optional[float] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    selected_features: Optional[List[str]] = None,
    activate: bool = True,
    scaler: Optional[str] = None,
    fit_intercept: bool = True,
    positive: bool = False,
    C: float = 1.0,
    max_iter: int = 1000,
    class_weight: Optional[str] = None,
) -> Dict[str, Any]:
    """Обучает модель (LinearRegression или LogisticRegression) с пользовательскими гиперпараметрами и сохраняет в БД."""
    if project_code not in PROJECTS:
        raise ValueError("Неизвестный код задачи.")

    config = PROJECTS[project_code]
    task_type = config["task_type"]
    target = config["target"]
    algorithm = "logreg" if task_type == "classification" else "linear"
    scaler_key = _normalize_scaler_key(scaler, task_type)

    allowed_features = list(config["features"])
    if selected_features:
        feature_columns = [c for c in allowed_features if c in selected_features]
    else:
        feature_columns = allowed_features
    if not feature_columns:
        raise ValueError("Необходимо выбрать хотя бы один признак для обучения.")

    data, numeric, categorical = _prepare_dataset(target, feature_columns, task_type)

    max_test = 0.2 if len(data) < 50 else 0.4
    test_size = float(np.clip(test_size, 0.1, max_test))

    X = data[feature_columns]
    y = data[target]
    stratify_arg = y if task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )

    t0 = time.perf_counter()
    if task_type == "classification":
        c_val = float(np.clip(C, 0.001, 1000.0))
        m_iter = int(np.clip(max_iter, 100, 10000))
        cw = "balanced" if class_weight == "balanced" else None
        est = LogisticRegression(
            C=c_val,
            max_iter=m_iter,
            class_weight=cw,
            random_state=random_state,
        )
        algo_label = f"LogisticRegression (C={c_val}, cw={cw or 'none'})"
        train_method = f"L-BFGS (LogisticRegression, scaler={SCALERS[scaler_key][0]})"
        params = {
            "C": c_val,
            "max_iter": m_iter,
            "class_weight": cw,
            "scaler": scaler_key,
            "stratify": True,
        }
    else:
        est = LinearRegression(fit_intercept=bool(fit_intercept), positive=bool(positive))
        algo_label = f"LinearRegression (intercept={'Да' if fit_intercept else 'Нет'}, pos={'Да' if positive else 'Нет'})"
        train_method = f"OLS (LinearRegression, scaler={SCALERS[scaler_key][0]})"
        params = {
            "fit_intercept": bool(fit_intercept),
            "positive": bool(positive),
            "scaler": scaler_key,
        }

    pipe = Pipeline([
        ("preprocessing", _build_preprocessor(numeric, categorical, scaler_key=scaler_key)),
        ("estimator", est),
    ])
    pipe.fit(X_train, y_train)
    pred_tr = pipe.predict(X_train)
    pred_te = pipe.predict(X_test)
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    m = _compute_metrics(
        task_type, y_train, pred_tr, y_test, pred_te, len(data), len(feature_columns), y, target_col=target
    )

    if task_type == "regression":
        primary_val = m["test"]["MAE"]
        secondary_val = m["test"]["R2"]
        met_primary = (target_threshold is None) or (primary_val <= target_threshold)
        met_secondary = (secondary_threshold is None) or (secondary_val >= secondary_threshold)
    else:
        primary_val = m["test"]["ACCURACY"]
        secondary_val = m["test"]["F1_MACRO"]
        met_primary = (target_threshold is None) or (primary_val >= target_threshold)
        met_secondary = (secondary_threshold is None) or (secondary_val >= secondary_threshold)
    met_goal = bool(met_primary and met_secondary)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    iteration_code = f"{project_code}_{algorithm.upper()}_{stamp}"
    model_rel_path = f"models/{iteration_code}.joblib"
    _dump_pipeline(pipe, BASE_DIR / model_rel_path)

    full_hyperparams = dict(params)
    full_hyperparams.update({
        "test_size": test_size,
        "random_state": random_state,
        "target_threshold": target_threshold,
        "secondary_threshold": secondary_threshold,
        "threshold_met": met_goal,
        "features_count": len(feature_columns),
    })

    model_id = _save_model_to_db(
        project_code=project_code,
        config=config,
        pipeline=pipe,
        numeric=numeric,
        categorical=categorical,
        metrics=m,
        model_rel_path=model_rel_path,
        iteration_code=iteration_code,
        algorithm_name=algo_label,
        train_method=train_method,
        hyperparams=full_hyperparams,
        scaler_key=scaler_key,
        test_size=test_size,
        random_state=random_state,
        set_active=activate,
    )

    bundle = {
        "model_id": model_id,
        "iteration_code": iteration_code,
        "algorithm_name": algo_label,
        "pipeline": pipe,
        "config": config,
        "metrics": m,
        "meta": _build_bundle_meta(
            test_size=test_size,
            random_state=random_state,
            scaler_key=scaler_key,
            hyperparams=full_hyperparams,
            trained_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            train_method=train_method,
        ),
        "feature_columns": feature_columns,
        "numeric": numeric,
        "categorical": categorical,
        "data": data,
        "y_train": y_train.to_numpy(),
        "pred_train": np.asarray(pred_tr),
        "y_test": y_test.to_numpy(),
        "pred_test": np.asarray(pred_te),
    }
    _MODEL_ID_CACHE[model_id] = bundle
    if activate:
        _MODEL_CACHE[project_code] = bundle

    return {
        "model_id": model_id,
        "project_code": project_code,
        "task_type": task_type,
        "target": target,
        "iteration_code": iteration_code,
        "algorithm_name": algo_label,
        "scaler_label": SCALERS[scaler_key][1],
        "metrics": m,
        "met_goal": met_goal,
        "target_threshold": target_threshold,
        "secondary_threshold": secondary_threshold,
        "activated": activate,
        "total_ms": dur_ms,
        "trials": [{
            "label": algo_label,
            "primary_val": round(primary_val, 4),
            "secondary_val": round(secondary_val, 4),
            "met_goal": met_goal,
            "duration_ms": dur_ms,
        }],
    }


def get_model_iterations_for_task(project_code: str) -> List[Dict[str, Any]]:
    """Возвращает все обученные итерации модели для заданной задачи с их метриками из БД."""
    target = PROJECTS[project_code]["target"]
    with get_connection() as conn:
        models = conn.execute(
            'SELECT m."id_модели", m."код_итерации", m."алгоритм", m."дата_обучения", '
            'm."активна", m."доля_тестовой_выборки", m."гиперпараметры_json" '
            'FROM "МОДЕЛЬ" m '
            'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'WHERE p."код_признака" = ? '
            'ORDER BY m."активна" DESC, m."id_модели" DESC',
            (target,),
        ).fetchall()

        result = []
        for m in models:
            scores = conn.execute(
                'SELECT s."код_метрики", o."выборка", o."значение" '
                'FROM "ОЦЕНКА_МОДЕЛИ" o '
                'JOIN "СПРАВОЧНИК_МЕТРИК" s ON s."id_метрики" = o."id_метрики" '
                'WHERE o."id_модели" = ?',
                (m["id_модели"],),
            ).fetchall()
            m_train, m_test = {}, {}
            for sc in scores:
                if sc["выборка"] == "train":
                    m_train[sc["код_метрики"]] = sc["значение"]
                elif sc["выборка"] == "test":
                    m_test[sc["код_метрики"]] = sc["значение"]
            ts = float(m["доля_тестовой_выборки"] or 0.2)
            test_pct = int(round(ts * 100))
            train_pct = 100 - test_pct
            result.append({
                "id": m["id_модели"],
                "code": m["код_итерации"],
                "algorithm": m["алгоритм"],
                "trained_at": m["дата_обучения"],
                "active": bool(m["активна"]),
                "split_label": f"{train_pct}/{test_pct}",
                "metrics_train": m_train,
                "metrics_test": m_test,
            })
    return result


def get_all_models_with_metrics() -> List[Dict[str, Any]]:
    """Возвращает полный список всех обученных моделей для панели супер-админа."""
    target_to_code = {cfg["target"]: code for code, cfg in PROJECTS.items()}
    with get_connection() as conn:
        rows = conn.execute(
            'SELECT m."id_модели", m."код_итерации", m."алгоритм", m."дата_обучения", m."активна", '
            'm."доля_тестовой_выборки", m."гиперпараметры_json", '
            'z."название" AS "задача", p."код_признака" AS "таргет" '
            'FROM "МОДЕЛЬ" m '
            'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'ORDER BY m."активна" DESC, m."id_модели" DESC'
        ).fetchall()

        result = []
        for r in rows:
            scores = conn.execute(
                'SELECT s."код_метрики", o."значение" '
                'FROM "ОЦЕНКА_МОДЕЛИ" o '
                'JOIN "СПРАВОЧНИК_МЕТРИК" s ON s."id_метрики" = o."id_метрики" '
                'WHERE o."id_модели" = ? AND o."выборка" = "test"',
                (r["id_модели"],),
            ).fetchall()
            test_m = {sc["код_метрики"]: sc["значение"] for sc in scores}
            pcode = target_to_code.get(r["таргет"], "")
            try:
                hp = json.loads(r["гиперпараметры_json"] or "{}")
            except Exception:
                hp = {}
            task_t = PROJECTS.get(pcode, {}).get("task_type", "regression")
            sc_key = _normalize_scaler_key(hp.get("scaler"), task_t)
            ts = float(r["доля_тестовой_выборки"] or 0.2)
            test_pct = int(round(ts * 100))
            result.append({
                "id": r["id_модели"],
                "project_code": pcode,
                "iteration_code": r["код_итерации"],
                "algorithm": r["алгоритм"],
                "scaler": SCALERS.get(sc_key, SCALERS["standard"])[0],
                "trained_at": r["дата_обучения"],
                "active": bool(r["активна"]),
                "test_size": ts,
                "split_label": f"{100 - test_pct}/{test_pct}",
                "task_name": r["задача"],
                "target": r["таргет"],
                "test_metrics": test_m,
            })
    return result


def activate_model_by_id(model_id: int) -> Tuple[bool, str]:
    """Делает указанную итерацию модели активной для своей задачи и обновляет кэш."""
    target_to_code = {cfg["target"]: code for code, cfg in PROJECTS.items()}
    with get_connection() as conn:
        row = conn.execute(
            'SELECT m.*, p."код_признака" AS "таргет" '
            'FROM "МОДЕЛЬ" m '
            'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'WHERE m."id_модели" = ?',
            (model_id,),
        ).fetchone()
        if not row:
            return False, "Модель не найдена."

        pcode = target_to_code.get(row["таргет"])
        if not pcode:
            return False, "Неизвестная задача для выбранной модели."

        bundle = _load_bundle_from_model_row(pcode, row)
        if bundle is None:
            return False, "Не удалось загрузить или восстановить файл модели."

        conn.execute('UPDATE "МОДЕЛЬ" SET "активна" = 0 WHERE "id_задачи" = ?', (row["id_задачи"],))
        conn.execute('UPDATE "МОДЕЛЬ" SET "активна" = 1 WHERE "id_модели" = ?', (model_id,))
        conn.commit()

    _MODEL_CACHE[pcode] = bundle
    _MODEL_ID_CACHE[model_id] = bundle
    return True, f"Модель «{row['код_итерации']}» ({row['алгоритм']}) активирована для задачи {pcode}."


def get_test_questions(project_code: str, model_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Формирует список вопросов теста на основе признаков выбранной модели задачи."""
    bundle = get_project_bundle(project_code, model_id=model_id)
    questions = []
    for idx, col in enumerate(bundle["feature_columns"], start=1):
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


def predict_from_form(
    project_code: str,
    form_data: Dict[str, Any],
    model_id: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Валидирует ответы теста, выполняет прогноз (с 95% доверительным интервалом) и возвращает результат."""
    bundle = get_project_bundle(project_code, model_id=model_id)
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
        top_prob = float(probabilities.get(str(pred_cls), 0.0))
        ci_low, ci_high = _wilson_ci95(top_prob, bundle["metrics"]["test_size"])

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
            "iteration_code": bundle["iteration_code"],
            "algorithm_name": bundle["algorithm_name"],
            "task_type": "classification",
            "raw_prediction": pred_cls,
            "prediction": pred_cls,
            "predicted_label": cat_labels.get(str(pred_cls), f"Уровень {pred_cls}"),
            "probabilities": probabilities,
            "class_probs": class_probs,
            "ci_low": round(ci_low * 100, 1),
            "ci_high": round(ci_high * 100, 1),
            "elapsed_ms": round(elapsed_ms, 3),
            "interpretation": interpret_prediction(project_code, pred_cls),
            "cleaned_inputs": cleaned,
        }
        return result, []

    raw_pred = float(bundle["pipeline"].predict(X_row)[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    low, high = config["clip_range"]
    clipped_pred = float(np.clip(raw_pred, low, high))
    ci_half = float(bundle["metrics"].get("ci95_half_width", 0.0))
    ci_low = float(np.clip(raw_pred - ci_half, low, high))
    ci_high = float(np.clip(raw_pred + ci_half, low, high))

    result = {
        "model_id": bundle["model_id"],
        "iteration_code": bundle["iteration_code"],
        "algorithm_name": bundle["algorithm_name"],
        "task_type": "regression",
        "raw_prediction": round(raw_pred, 3),
        "prediction": round(clipped_pred, 2),
        "ci_low": round(ci_low, 2),
        "ci_high": round(ci_high, 2),
        "ci_half_width": round(ci_half, 2),
        "probabilities": None,
        "elapsed_ms": round(elapsed_ms, 3),
        "interpretation": interpret_prediction(project_code, clipped_pred),
        "cleaned_inputs": cleaned,
    }
    return result, []
