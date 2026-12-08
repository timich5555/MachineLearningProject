"""Слой работы с базой данных SQLite по информационной модели NHANES (PHQ-9 и INDFMPIR)."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from security import hash_password, verify_password

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "ml_project.db"
SCHEMA_PATH = BASE_DIR / "database" / "schema.sql"
DATA_FILE = BASE_DIR / "output" / "model_dataset.csv"

FEATURE_META: Dict[str, Dict[str, Any]] = {
    "SEQN": {
        "name": "Идентификатор респондента NHANES",
        "type": "identifier",
        "role": "identifier",
        "description": "Уникальный идентификатор участника NHANES; не используется как предиктор.",
    },
    "PHQ9_total": {
        "name": "Суммарный балл депрессии PHQ-9",
        "type": "numeric",
        "role": "target",
        "description": "Сумма 9 пунктов опросника депрессии PHQ-9 (от 0 до 27).",
    },
    "INDFMPIR": {
        "name": "Отношение дохода семьи к уровню бедности (INDFMPIR)",
        "type": "numeric",
        "role": "target",
        "description": "Отношение дохода семьи к официальной черте бедности (от 0 до 5; 5 означает «5 и выше»).",
    },
    "RIDAGEYR": {
        "name": "Возраст (лет)",
        "type": "numeric",
        "role": "predictor",
        "description": "Возраст участника в годах (80 означает «80 и старше»).",
    },
    "RIAGENDR": {
        "name": "Пол",
        "type": "categorical",
        "role": "predictor",
        "description": "Пол участника: 1 — мужской, 2 — женский.",
        "categories": [
            ("1", "Мужской", 1),
            ("2", "Женский", 2),
        ],
    },
    "DMDEDUC2": {
        "name": "Уровень образования",
        "type": "categorical",
        "role": "predictor",
        "description": "Образование взрослых участников (1 — ниже 9 класса … 5 — высшее и выше).",
        "categories": [
            ("1", "Ниже 9 класса", 1),
            ("2", "9–11 классы (без диплома средней школы)", 2),
            ("3", "Средняя школа / GED", 3),
            ("4", "Неполное высшее / колледж (Associate)", 4),
            ("5", "Высшее образование (бакалавриат и выше)", 5),
        ],
    },
    "DMDMARTZ": {
        "name": "Семейное положение",
        "type": "categorical",
        "role": "predictor",
        "description": "Семейное положение участника.",
        "categories": [
            ("1", "В браке или проживает с партнёром", 1),
            ("2", "Вдовец / разведён / проживает раздельно", 2),
            ("3", "Никогда не состоял в браке", 3),
        ],
    },
    "DMDHHSIZ": {
        "name": "Размер домохозяйства",
        "type": "categorical",
        "role": "predictor",
        "description": "Количество человек в домохозяйстве (7 означает «7 и больше»).",
        "categories": [
            ("1", "1 человек", 1),
            ("2", "2 человека", 2),
            ("3", "3 человека", 3),
            ("4", "4 человека", 4),
            ("5", "5 человек", 5),
            ("6", "6 человек", 6),
            ("7", "7 и более человек", 7),
        ],
    },
    "average_sleep_hours": {
        "name": "Средняя продолжительность сна (часов в сутки)",
        "type": "numeric",
        "role": "predictor",
        "description": "Взвешенная средняя продолжительность сна в сутки с учётом будней и выходных (2–14 ч).",
    },
    "SMQ020": {
        "name": "Выкурили не менее 100 сигарет за жизнь",
        "type": "categorical",
        "role": "predictor",
        "description": "Курил ли участник не менее 100 сигарет за всю жизнь (1 — да, 0 — нет).",
        "categories": [
            ("0", "Нет", 1),
            ("1", "Да", 2),
        ],
    },
    "SMQ040": {
        "name": "Текущая частота курения",
        "type": "categorical",
        "role": "predictor",
        "description": "Как часто участник курит в настоящее время.",
        "categories": [
            ("1", "Каждый день", 1),
            ("2", "Иногда (в некоторые дни)", 2),
            ("3", "В настоящее время не курит", 3),
        ],
    },
    "ALQ121": {
        "name": "Число случаев употребления алкоголя за год",
        "type": "numeric",
        "role": "predictor",
        "description": "Оценка количества дней/случаев употребления алкоголя за последние 12 месяцев (0–365).",
    },
    "ALQ130": {
        "name": "Среднее число порций алкоголя в день употребления",
        "type": "numeric",
        "role": "predictor",
        "description": "Среднее количество стандартных порций алкоголя за день употребления (0–15, где 15 = 15+).",
    },
    "ALQ142": {
        "name": "Число случаев сильного употребления алкоголя за год",
        "type": "numeric",
        "role": "predictor",
        "description": "Оценка количества эпизодов интенсивного употребления алкоголя (4+/5+ порций) за год (0–365).",
    },
    "moderate_activity_min_week": {
        "name": "Умеренная физическая активность (минут в неделю)",
        "type": "numeric",
        "role": "predictor",
        "description": "Оценка времени умеренной физической активности в неделю (мин/нед).",
    },
    "vigorous_activity_min_week": {
        "name": "Интенсивная физическая активность (минут в неделю)",
        "type": "numeric",
        "role": "predictor",
        "description": "Оценка времени интенсивной физической активности в неделю (мин/нед).",
    },
    "sedentary_minutes": {
        "name": "Сидячее время за день (минут)",
        "type": "numeric",
        "role": "predictor",
        "description": "Количество минут в типичный день, проводимых сидя (0–1440).",
    },
    "FSDAD": {
        "name": "Продовольственная безопасность взрослых",
        "type": "categorical",
        "role": "predictor",
        "description": "Категория продовольственной обеспеченности взрослых (1 — полная … 4 — очень низкая).",
        "categories": [
            ("1", "Полная обеспеченность", 1),
            ("2", "Пограничная обеспеченность", 2),
            ("3", "Низкая обеспеченность", 3),
            ("4", "Очень низкая обеспеченность", 4),
        ],
    },
    "INQ300": {
        "name": "Наличие сбережений свыше 5 000 долларов",
        "type": "categorical",
        "role": "predictor",
        "description": "Есть ли у семьи сбережения/наличные активы свыше 5 000 $ (1 — да, 0 — нет).",
        "categories": [
            ("0", "Нет", 1),
            ("1", "Да", 2),
        ],
    },
    "moderate_activity_category": {
        "name": "Категория умеренной физической активности",
        "type": "categorical",
        "role": "predictor",
        "description": "Категориальное представление умеренной активности (low / medium / high).",
        "categories": [
            ("low", "Низкая", 1),
            ("medium", "Средняя", 2),
            ("high", "Высокая", 3),
        ],
    },
    "vigorous_activity_category": {
        "name": "Категория интенсивной физической активности",
        "type": "categorical",
        "role": "predictor",
        "description": "Категориальное представление интенсивной активности (low / medium / high).",
        "categories": [
            ("low", "Низкая", 1),
            ("medium", "Средняя", 2),
            ("high", "Высокая", 3),
        ],
    },
}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(db_path: Path = DB_PATH) -> None:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as conn:
        conn.executescript(schema_sql)


def seed_reference_data(db_path: Path = DB_PATH, load_observations: bool = True) -> int:
    """Заполняет справочники, демо-пользователей, датасет, признаки, категории и наблюдения."""
    init_schema(db_path)
    df = pd.read_csv(DATA_FILE)

    with get_connection(db_path) as conn:
        cur = conn.cursor()

        # 1. РОЛЬ_ПОЛЬЗОВАТЕЛЯ
        roles = [
            ("admin", "Администратор", "Полный доступ к системе, просмотр всех прогнозов и моделей"),
            ("researcher", "Исследователь", "Доступ к анализу данных, метрикам и тестированию моделей"),
            ("user", "Пользователь", "Стандартный пользователь: прохождение тестов и просмотр своей истории"),
        ]
        cur.executemany(
            'INSERT OR IGNORE INTO "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" ("код_роли", "название", "описание") VALUES (?, ?, ?)',
            roles,
        )

        # Демо-пользователи (пароли захэшированы PBKDF2-HMAC-SHA256)
        role_map = {
            row["код_роли"]: row["id_роли"]
            for row in cur.execute('SELECT "id_роли", "код_роли" FROM "РОЛЬ_ПОЛЬЗОВАТЕЛЯ"')
        }
        demo_users = [
            (role_map["admin"], "admin", hash_password("admin123"), "admin@nhanes-ml.local", 1),
            (role_map["user"], "student", hash_password("student123"), "student@nhanes-ml.local", 1),
        ]
        for u in demo_users:
            cur.execute(
                'INSERT OR IGNORE INTO "ПОЛЬЗОВАТЕЛЬ" ("id_роли", "логин", "хеш_пароля", "эл_почта", "активен") '
                'VALUES (?, ?, ?, ?, ?)',
                u,
            )

        # 2. ТИП_ПРИЗНАКА
        feature_types = [
            ("numeric", "Количественный", "Непрерывный или дискретный числовой признак"),
            ("categorical", "Категориальный", "Номинальный или порядковый категориальный признак"),
            ("identifier", "Идентификатор", "Технический ключ респондента (не является предиктором)"),
        ]
        cur.executemany(
            'INSERT OR IGNORE INTO "ТИП_ПРИЗНАКА" ("код_типа", "название", "описание") VALUES (?, ?, ?)',
            feature_types,
        )
        ftype_map = {
            row["код_типа"]: row["id_типа_признака"]
            for row in cur.execute('SELECT "id_типа_признака", "код_типа" FROM "ТИП_ПРИЗНАКА"')
        }

        # 3. ТИП_ЗАДАЧИ_ЗМО
        task_types = [
            ("regression", "Регрессия", "Прогнозирование непрерывной числовой целевой переменной"),
            ("classification", "Классификация", "Прогнозирование дискретной метки класса"),
        ]
        cur.executemany(
            'INSERT OR IGNORE INTO "ТИП_ЗАДАЧИ_ЗМО" ("код_типа", "название", "описание") VALUES (?, ?, ?)',
            task_types,
        )
        ttype_map = {
            row["код_типа"]: row["id_типа_задачи"]
            for row in cur.execute('SELECT "id_типа_задачи", "код_типа" FROM "ТИП_ЗАДАЧИ_ЗМО"')
        }

        # 4. СПРАВОЧНИК_МЕТРИК
        # 4. СПРАВОЧНИК_МЕТРИК
        metrics_ref = [
            ("MAE", "Средняя абсолютная ошибка (Mean Absolute Error)", "min"),
            ("MSE", "Среднеквадратичная ошибка (Mean Squared Error)", "min"),
            ("RMSE", "Корень из среднеквадратичной ошибки (Root Mean Squared Error)", "min"),
            ("R2", "Коэффициент детерминации (R²)", "max"),
            ("ACCURACY", "Доля правильных ответов (Accuracy)", "max"),
            ("F1_MACRO", "Макро-усреднённая F1-мера (F1 Macro)", "max"),
            ("PRECISION_MACRO", "Макро-усреднённая точность (Precision Macro)", "max"),
            ("RECALL_MACRO", "Макро-усреднённая полнота (Recall Macro)", "max"),
        ]
        cur.executemany(
            'INSERT OR IGNORE INTO "СПРАВОЧНИК_МЕТРИК" ("код_метрики", "название", "направление_оптимизации") VALUES (?, ?, ?)',
            metrics_ref,
        )

        # 5. ДАТАСЕТ
        existing_ds = cur.execute(
            'SELECT "id_датасета" FROM "ДАТАСЕТ" WHERE "имя_файла" = ?',
            ("model_dataset.csv",),
        ).fetchone()
        if existing_ds:
            dataset_id = existing_ds["id_датасета"]
        else:
            cur.execute(
                'INSERT INTO "ДАТАСЕТ" ("название", "источник", "описание", "имя_файла", "число_строк", "число_признаков") '
                'VALUES (?, ?, ?, ?, ?, ?)',
                (
                    "NHANES 2021–2023 (взрослые респонденты, PHQ-9 и INDFMPIR)",
                    "NHANES (август 2021 – август 2023)",
                    "Объединённый датасет демографических, социально-экономических и поведенческих признаков взрослых участников NHANES.",
                    "model_dataset.csv",
                    int(len(df)),
                    int(len(df.columns)),
                ),
            )
            dataset_id = cur.lastrowid

        # 6. ПРИЗНАК и 7. ЗНАЧЕНИЕ_КАТЕГОРИИ
        feature_id_map: Dict[str, int] = {}
        for col in df.columns:
            meta = FEATURE_META.get(
                col,
                {
                    "name": col,
                    "type": "numeric" if pd.api.types.is_numeric_dtype(df[col]) else "categorical",
                    "role": "predictor",
                    "description": col,
                },
            )
            num_series = pd.to_numeric(df[col], errors="coerce")
            min_val = float(num_series.min()) if num_series.notna().any() else None
            max_val = float(num_series.max()) if num_series.notna().any() else None

            cur.execute(
                'INSERT OR IGNORE INTO "ПРИЗНАК" '
                '("id_датасета", "id_типа_признака", "код_признака", "описание", "роль_в_датасете", "минимум", "максимум") '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    dataset_id,
                    ftype_map[meta["type"]],
                    col,
                    meta["description"],
                    meta["role"],
                    min_val,
                    max_val,
                ),
            )
            row = cur.execute(
                'SELECT "id_признака" FROM "ПРИЗНАК" WHERE "id_датасета" = ? AND "код_признака" = ?',
                (dataset_id, col),
            ).fetchone()
            fid = row["id_признака"]
            feature_id_map[col] = fid

            for code, label, order in meta.get("categories", []):
                cur.execute(
                    'INSERT OR IGNORE INTO "ЗНАЧЕНИЕ_КАТЕГОРИИ" '
                    '("id_признака", "код_значения", "расшифровка", "порядок_сортировки") '
                    'VALUES (?, ?, ?, ?)',
                    (fid, str(code), label, order),
                )

        # 8. ЗАДАЧА_ЗМО (2 задачи линейной регрессии + 1 задача классификации)
        tasks_data = [
            (
                "regression",
                "Предсказание суммарного балла депрессии PHQ-9",
                "PHQ9_total",
                "Предсказать суммарный балл по опроснику депрессии PHQ-9 (от 0 до 27) по демографическим, социальным и поведенческим признакам взрослого участника NHANES 2021–2023.",
                "Непрерывная регрессия (0–27); интерпретация по клиническим порогам: 0–4 минимальные, 5–9 лёгкие, 10–14 умеренные, 15–19 умеренно тяжёлые, 20–27 тяжёлые.",
            ),
            (
                "regression",
                "Предсказание относительного показателя дохода семьи INDFMPIR",
                "INDFMPIR",
                "Предсказать отношение дохода семьи к официальному уровню бедности (INDFMPIR, от 0 до 5) по демографическим, социальным и поведенческим характеристикам взрослого участника NHANES 2021–2023.",
                "Непрерывная регрессия (0–5, обрезка сверху на значении 5); пропуски целевой переменной исключены из обучения.",
            ),
            (
                "classification",
                "Классификация уровня образования DMDEDUC2 (1–5)",
                "DMDEDUC2",
                "Классифицировать уровень образования взрослого участника NHANES (категории 1–5) по социально-демографическим, экономическим и поведенческим признакам.",
                "Многоклассовая классификация (5 классов: 1 — ниже 9 класса, 2 — 9–11 классы, 3 — средняя школа/GED, 4 — колледж/Associate, 5 — высшее образование).",
            ),
        ]
        for task_type_code, title, target_col, formulation, disc_rule in tasks_data:
            exists = cur.execute(
                'SELECT "id_задачи" FROM "ЗАДАЧА_ЗМО" WHERE "id_датасета" = ? AND "id_целевого_признака" = ?',
                (dataset_id, feature_id_map[target_col]),
            ).fetchone()
            if not exists:
                cur.execute(
                    'INSERT INTO "ЗАДАЧА_ЗМО" '
                    '("id_типа_задачи", "id_датасета", "id_целевого_признака", "название", "формулировка", "правило_дискретизации") '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    (
                        ttype_map[task_type_code],
                        dataset_id,
                        feature_id_map[target_col],
                        title,
                        formulation,
                        disc_rule,
                    ),
                )
        # 9. НАБЛЮДЕНИЕ и 10. ЗНАЧЕНИЕ_ПРИЗНАКА_НАБЛЮДЕНИЯ
        if load_observations:
            obs_count = cur.execute(
                'SELECT COUNT(*) AS cnt FROM "НАБЛЮДЕНИЕ" WHERE "id_датасета" = ?',
                (dataset_id,),
            ).fetchone()["cnt"]
            if obs_count == 0:
                obs_rows = [
                    (dataset_id, int(row_seqn), idx + 1)
                    for idx, row_seqn in enumerate(df["SEQN"].tolist())
                ]
                cur.executemany(
                    'INSERT INTO "НАБЛЮДЕНИЕ" ("id_датасета", "seqn", "номер_строки") VALUES (?, ?, ?)',
                    obs_rows,
                )
                seqn_to_obs = {
                    r["seqn"]: r["id_наблюдения"]
                    for r in cur.execute(
                        'SELECT "id_наблюдения", "seqn" FROM "НАБЛЮДЕНИЕ" WHERE "id_датасета" = ?',
                        (dataset_id,),
                    )
                }

                cat_cols = {
                    c for c, m in FEATURE_META.items() if m.get("type") == "categorical"
                }
                val_rows: List[Tuple[int, int, Optional[float], Optional[str]]] = []
                columns = list(df.columns)
                for record in df.itertuples(index=False):
                    obs_id = seqn_to_obs[int(record.SEQN)]
                    for col, raw_val in zip(columns, record):
                        if pd.isna(raw_val):
                            continue
                        fid = feature_id_map[col]
                        if col in cat_cols:
                            if isinstance(raw_val, float) and raw_val.is_integer():
                                cat_str = str(int(raw_val))
                            else:
                                cat_str = str(raw_val)
                            val_rows.append((obs_id, fid, None, cat_str))
                        else:
                            val_rows.append((obs_id, fid, float(raw_val), None))

                cur.executemany(
                    'INSERT INTO "ЗНАЧЕНИЕ_ПРИЗНАКА_НАБЛЮДЕНИЯ" '
                    '("id_наблюдения", "id_признака", "числовое_значение", "категориальное_значение") '
                    'VALUES (?, ?, ?, ?)',
                    val_rows,
                )

        conn.commit()
    return dataset_id


def create_user(login: str, email: str, password: str, role_code: str = "user") -> Tuple[bool, str, Optional[int]]:
    login = login.strip()
    email = email.strip().lower()
    if len(login) < 3:
        return False, "Логин должен содержать не менее 3 символов.", None
    if "@" not in email or "." not in email.split("@")[-1]:
        return False, "Введите корректный адрес электронной почты.", None
    if len(password) < 6:
        return False, "Пароль должен содержать не менее 6 символов.", None

    pw_hash = hash_password(password)
    with get_connection() as conn:
        role_row = conn.execute(
            'SELECT "id_роли" FROM "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" WHERE "код_роли" = ?',
            (role_code,),
        ).fetchone()
        if not role_row:
            return False, "Роль пользователя не найдена в справочнике.", None
        try:
            cur = conn.execute(
                'INSERT INTO "ПОЛЬЗОВАТЕЛЬ" ("id_роли", "логин", "хеш_пароля", "эл_почта", "активен") '
                'VALUES (?, ?, ?, ?, 1)',
                (role_row["id_роли"], login, pw_hash, email),
            )
            conn.commit()
            return True, "Регистрация прошла успешно.", cur.lastrowid
        except sqlite3.IntegrityError as exc:
            msg = str(exc)
            if "логин" in msg:
                return False, "Пользователь с таким логином уже существует.", None
            if "эл_почта" in msg:
                return False, "Пользователь с такой электронной почтой уже зарегистрирован.", None
            return False, "Логин или электронная почта уже заняты.", None


def authenticate_user(login_or_email: str, password: str) -> Optional[Dict[str, Any]]:
    ident = login_or_email.strip()
    with get_connection() as conn:
        row = conn.execute(
            'SELECT u."id_пользователя", u."логин", u."хеш_пароля", u."эл_почта", '
            'u."активен", u."дата_регистрации", r."код_роли", r."название" AS "роль_название" '
            'FROM "ПОЛЬЗОВАТЕЛЬ" u '
            'JOIN "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" r ON r."id_роли" = u."id_роли" '
            'WHERE u."логин" = ? OR lower(u."эл_почта") = lower(?)',
            (ident, ident),
        ).fetchone()

    if not row or not row["активен"]:
        return None
    if not verify_password(password, row["хеш_пароля"]):
        return None

    return {
        "id": row["id_пользователя"],
        "login": row["логин"],
        "email": row["эл_почта"],
        "role_code": row["код_роли"],
        "role_name": row["роль_название"],
        "registered_at": row["дата_регистрации"],
        "is_superadmin": (row["логин"] == "admin" and row["код_роли"] == "admin"),
    }


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with get_connection() as conn:
        row = conn.execute(
            'SELECT u."id_пользователя", u."логин", u."эл_почта", '
            'u."активен", u."дата_регистрации", r."код_роли", r."название" AS "роль_название" '
            'FROM "ПОЛЬЗОВАТЕЛЬ" u '
            'JOIN "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" r ON r."id_роли" = u."id_роли" '
            'WHERE u."id_пользователя" = ?',
            (user_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id_пользователя"],
        "login": row["логин"],
        "email": row["эл_почта"],
        "role_code": row["код_роли"],
        "role_name": row["роль_название"],
        "registered_at": row["дата_регистрации"],
        "active": bool(row["активен"]),
        "is_superadmin": (row["логин"] == "admin" and row["код_роли"] == "admin"),
    }


def get_feature_categories(feature_code: str) -> List[Dict[str, str]]:
    with get_connection() as conn:
        rows = conn.execute(
            'SELECT z."код_значения", z."расшифровка" '
            'FROM "ЗНАЧЕНИЕ_КАТЕГОРИИ" z '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_признака" '
            'WHERE p."код_признака" = ? '
            'ORDER BY z."порядок_сортировки" ASC',
            (feature_code,),
        ).fetchall()
    return [{"code": r["код_значения"], "label": r["расшифровка"]} for r in rows]


def log_inference(
    user_id: int,
    model_id: int,
    input_data: Dict[str, Any],
    prediction: float,
    elapsed_ms: float,
    observation_id: Optional[int] = None,
    probabilities: Optional[Dict[str, Any]] = None,
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            'INSERT INTO "ЛОГ_ИНФЕРЕНСА" '
            '("id_пользователя", "id_модели", "id_наблюдения", '
            '"входные_данные_json", "предсказание", "вероятности_json", "время_выполнения_мс") '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                user_id,
                model_id,
                observation_id,
                json.dumps(input_data, ensure_ascii=False),
                float(prediction),
                json.dumps(probabilities, ensure_ascii=False) if probabilities else None,
                round(float(elapsed_ms), 3),
            ),
        )
        conn.commit()
        return cur.lastrowid


def get_inference_history(user_id: int, is_admin: bool = False, limit: int = 50) -> List[Dict[str, Any]]:
    query = (
        'SELECT l."id_лога", l."предсказание", l."вероятности_json", l."время_выполнения_мс", l."дата_запроса", '
        'l."входные_данные_json", '
        'u."логин", '
        'm."код_итерации", m."алгоритм", '
        'z."название" AS "задача_название", '
        'p."код_признака" AS "целевой_признак" '
        'FROM "ЛОГ_ИНФЕРЕНСА" l '
        'JOIN "ПОЛЬЗОВАТЕЛЬ" u ON u."id_пользователя" = l."id_пользователя" '
        'JOIN "МОДЕЛЬ" m ON m."id_модели" = l."id_модели" '
        'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
        'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака"'
    )
    params: Tuple[Any, ...] = ()
    if not is_admin:
        query += ' WHERE l."id_пользователя" = ?'
        params = (user_id,)
    query += ' ORDER BY l."id_лога" DESC LIMIT ?'
    params = params + (limit,)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    edu_labels = {
        str(code): label
        for code, label, _ in FEATURE_META.get("DMDEDUC2", {}).get("categories", [])
    }

    result = []
    for r in rows:
        target = r["целевой_признак"]
        pred_val = r["предсказание"]
        if target == "DMDEDUC2":
            cls_code = str(int(round(pred_val)))
            pred_display = f"Уровень {cls_code} ({edu_labels.get(cls_code, cls_code)})"
        else:
            pred_display = f"{pred_val:.2f}"

        result.append({
            "id": r["id_лога"],
            "login": r["логин"],
            "task_name": r["задача_название"],
            "target": target,
            "iteration": r["код_итерации"],
            "algorithm": r["алгоритм"],
            "prediction": pred_val,
            "prediction_display": pred_display,
            "probabilities": json.loads(r["вероятности_json"]) if r["вероятности_json"] else None,
            "elapsed_ms": r["время_выполнения_мс"],
            "created_at": r["дата_запроса"],
            "inputs": json.loads(r["входные_данные_json"]),
        })
    return result


def get_database_summary() -> Dict[str, Any]:
    """Возвращает статистику по всем 16 таблицам информационной модели."""
    table_names = [
        "РОЛЬ_ПОЛЬЗОВАТЕЛЯ",
        "ПОЛЬЗОВАТЕЛЬ",
        "ЛОГ_ИНФЕРЕНСА",
        "ДАТАСЕТ",
        "ТИП_ПРИЗНАКА",
        "ПРИЗНАК",
        "ЗНАЧЕНИЕ_КАТЕГОРИИ",
        "НАБЛЮДЕНИЕ",
        "ЗНАЧЕНИЕ_ПРИЗНАКА_НАБЛЮДЕНИЯ",
        "ТИП_ЗАДАЧИ_ЗМО",
        "ЗАДАЧА_ЗМО",
        "МОДЕЛЬ",
        "СПРАВОЧНИК_МЕТРИК",
        "ОЦЕНКА_МОДЕЛИ",
        "ПРИЗНАКИ_МОДЕЛИ",
        "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ",
    ]
    tables = []
    with get_connection() as conn:
        for t in table_names:
            cnt = conn.execute(f'SELECT COUNT(*) AS cnt FROM "{t}"').fetchone()["cnt"]
            tables.append({"name": t, "count": cnt})
        models = conn.execute(
            'SELECT m."id_модели", m."код_итерации", m."алгоритм", m."дата_обучения", '
            'z."название" AS "задача", p."код_признака" AS "таргет" '
            'FROM "МОДЕЛЬ" m '
            'JOIN "ЗАДАЧА_ЗМО" z ON z."id_задачи" = m."id_задачи" '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = z."id_целевого_признака" '
            'WHERE m."активна" = 1 '
            'ORDER BY m."id_модели"'
        ).fetchall()
    return {"tables": tables, "models": [dict(m) for m in models]}


def get_all_users_with_stats() -> List[Dict[str, Any]]:
    """Возвращает список всех зарегистрированных пользователей со статистикой прохождения тестов."""
    with get_connection() as conn:
        rows = conn.execute(
            'SELECT u."id_пользователя", u."логин", u."эл_почта", u."дата_регистрации", u."активен", '
            'r."код_роли", r."название" AS "роль_название", '
            'COUNT(l."id_лога") AS "tests_count", '
            'MAX(l."дата_запроса") AS "last_activity" '
            'FROM "ПОЛЬЗОВАТЕЛЬ" u '
            'JOIN "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" r ON r."id_роли" = u."id_роли" '
            'LEFT JOIN "ЛОГ_ИНФЕРЕНСА" l ON l."id_пользователя" = u."id_пользователя" '
            'GROUP BY u."id_пользователя" '
            'ORDER BY (CASE WHEN u."логин" = "admin" THEN 0 WHEN r."код_роли" = "admin" THEN 1 ELSE 2 END), '
            'u."id_пользователя" ASC'
        ).fetchall()

    result = []
    for r in rows:
        result.append({
            "id": r["id_пользователя"],
            "login": r["логин"],
            "email": r["эл_почта"],
            "registered_at": r["дата_регистрации"],
            "active": bool(r["активен"]),
            "role_code": r["код_роли"],
            "role_name": r["роль_название"],
            "is_superadmin": (r["логин"] == "admin" and r["код_роли"] == "admin"),
            "tests_count": r["tests_count"],
            "last_activity": r["last_activity"],
        })
    return result


def set_user_role(target_user_id: int, new_role_code: str) -> Tuple[bool, str]:
    """Назначает или снимает роль администратора (главного админа изменить нельзя)."""
    if new_role_code not in ("admin", "user"):
        return False, "Недопустимая роль."

    with get_connection() as conn:
        user_row = conn.execute(
            'SELECT u."id_пользователя", u."логин", r."код_роли" '
            'FROM "ПОЛЬЗОВАТЕЛЬ" u '
            'JOIN "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" r ON r."id_роли" = u."id_роли" '
            'WHERE u."id_пользователя" = ?',
            (target_user_id,),
        ).fetchone()
        if not user_row:
            return False, "Пользователь не найден."
        if user_row["логин"] == "admin":
            return False, "Нельзя изменить роль главного администратора."

        role_row = conn.execute(
            'SELECT "id_роли" FROM "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" WHERE "код_роли" = ?',
            (new_role_code,),
        ).fetchone()
        if not role_row:
            return False, "Роль не найдена в справочнике."

        conn.execute(
            'UPDATE "ПОЛЬЗОВАТЕЛЬ" SET "id_роли" = ? WHERE "id_пользователя" = ?',
            (role_row["id_роли"], target_user_id),
        )
        conn.commit()

    if new_role_code == "admin":
        return True, f"Пользователь «{user_row['логин']}» назначен администратором."
    return True, f"Пользователь «{user_row['логин']}» снят с должности администратора."


def format_inputs_readable(inputs: Dict[str, Any]) -> List[Dict[str, str]]:
    """Преобразует словарь ответов теста в читаемый список пар «признак — значение»."""
    rows = []
    for col, val in inputs.items():
        meta = FEATURE_META.get(col, {})
        label = meta.get("name", col)
        display_val = str(val)
        if "categories" in meta:
            cat_map = {str(code): text for code, text, _ in meta["categories"]}
            if display_val in cat_map:
                display_val = f"{cat_map[display_val]} ({display_val})"
        rows.append({"code": col, "label": label, "value": display_val})
    return rows
