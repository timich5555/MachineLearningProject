PRAGMA foreign_keys = ON;

-- ============================================================================
-- Блок 1. Пользователи и журнал прогнозов (инференс)
-- ============================================================================

CREATE TABLE IF NOT EXISTS "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" (
    "id_роли" INTEGER PRIMARY KEY AUTOINCREMENT,
    "код_роли" TEXT NOT NULL UNIQUE,
    "название" TEXT NOT NULL,
    "описание" TEXT
);

CREATE TABLE IF NOT EXISTS "ПОЛЬЗОВАТЕЛЬ" (
    "id_пользователя" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_роли" INTEGER NOT NULL,
    "логин" TEXT NOT NULL UNIQUE,
    "хеш_пароля" TEXT NOT NULL,
    "эл_почта" TEXT NOT NULL UNIQUE,
    "дата_регистрации" TEXT NOT NULL DEFAULT (datetime('now')),
    "активен" INTEGER NOT NULL DEFAULT 1 CHECK ("активен" IN (0, 1)),
    FOREIGN KEY ("id_роли") REFERENCES "РОЛЬ_ПОЛЬЗОВАТЕЛЯ" ("id_роли")
        ON UPDATE CASCADE ON DELETE RESTRICT
);

-- ============================================================================
-- Блок 3. Датасет, признаки и справочники
-- ============================================================================

CREATE TABLE IF NOT EXISTS "ДАТАСЕТ" (
    "id_датасета" INTEGER PRIMARY KEY AUTOINCREMENT,
    "название" TEXT NOT NULL,
    "источник" TEXT NOT NULL,
    "описание" TEXT,
    "имя_файла" TEXT NOT NULL,
    "число_строк" INTEGER NOT NULL,
    "число_признаков" INTEGER NOT NULL,
    "дата_загрузки" TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS "ТИП_ПРИЗНАКА" (
    "id_типа_признака" INTEGER PRIMARY KEY AUTOINCREMENT,
    "код_типа" TEXT NOT NULL UNIQUE,
    "название" TEXT NOT NULL,
    "описание" TEXT
);

CREATE TABLE IF NOT EXISTS "ПРИЗНАК" (
    "id_признака" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_датасета" INTEGER NOT NULL,
    "id_типа_признака" INTEGER NOT NULL,
    "код_признака" TEXT NOT NULL,
    "описание" TEXT,
    "роль_в_датасете" TEXT NOT NULL CHECK ("роль_в_датасете" IN ('identifier', 'predictor', 'target')),
    "минимум" REAL,
    "максимум" REAL,
    UNIQUE ("id_датасета", "код_признака"),
    FOREIGN KEY ("id_датасета") REFERENCES "ДАТАСЕТ" ("id_датасета")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_типа_признака") REFERENCES "ТИП_ПРИЗНАКА" ("id_типа_признака")
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS "ЗНАЧЕНИЕ_КАТЕГОРИИ" (
    "id_значения_справочника" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_признака" INTEGER NOT NULL,
    "код_значения" TEXT NOT NULL,
    "расшифровка" TEXT NOT NULL,
    "порядок_сортировки" INTEGER NOT NULL DEFAULT 0,
    UNIQUE ("id_признака", "код_значения"),
    FOREIGN KEY ("id_признака") REFERENCES "ПРИЗНАК" ("id_признака")
        ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS "НАБЛЮДЕНИЕ" (
    "id_наблюдения" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_датасета" INTEGER NOT NULL,
    "seqn" INTEGER NOT NULL,
    "номер_строки" INTEGER NOT NULL,
    UNIQUE ("id_датасета", "seqn"),
    FOREIGN KEY ("id_датасета") REFERENCES "ДАТАСЕТ" ("id_датасета")
        ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS "ЗНАЧЕНИЕ_ПРИЗНАКА_НАБЛЮДЕНИЯ" (
    "id_наблюдения" INTEGER NOT NULL,
    "id_признака" INTEGER NOT NULL,
    "числовое_значение" REAL,
    "категориальное_значение" TEXT,
    PRIMARY KEY ("id_наблюдения", "id_признака"),
    FOREIGN KEY ("id_наблюдения") REFERENCES "НАБЛЮДЕНИЕ" ("id_наблюдения")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_признака") REFERENCES "ПРИЗНАК" ("id_признака")
        ON UPDATE CASCADE ON DELETE CASCADE
);

-- ============================================================================
-- Блок 2. Обучение моделей, метрики, веса и задачи ЗМО
-- ============================================================================

CREATE TABLE IF NOT EXISTS "ТИП_ЗАДАЧИ_ЗМО" (
    "id_типа_задачи" INTEGER PRIMARY KEY AUTOINCREMENT,
    "код_типа" TEXT NOT NULL UNIQUE,
    "название" TEXT NOT NULL,
    "описание" TEXT
);

CREATE TABLE IF NOT EXISTS "ЗАДАЧА_ЗМО" (
    "id_задачи" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_типа_задачи" INTEGER NOT NULL,
    "id_датасета" INTEGER NOT NULL,
    "id_целевого_признака" INTEGER NOT NULL,
    "название" TEXT NOT NULL,
    "формулировка" TEXT,
    "правило_дискретизации" TEXT,
    FOREIGN KEY ("id_типа_задачи") REFERENCES "ТИП_ЗАДАЧИ_ЗМО" ("id_типа_задачи")
        ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY ("id_датасета") REFERENCES "ДАТАСЕТ" ("id_датасета")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_целевого_признака") REFERENCES "ПРИЗНАК" ("id_признака")
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS "МОДЕЛЬ" (
    "id_модели" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_задачи" INTEGER NOT NULL,
    "код_итерации" TEXT NOT NULL UNIQUE,
    "алгоритм" TEXT NOT NULL,
    "метод_обучения" TEXT,
    "гиперпараметры_json" TEXT,
    "доля_обучающей_выборки" REAL NOT NULL,
    "доля_валидационной_выборки" REAL NOT NULL DEFAULT 0.0,
    "доля_тестовой_выборки" REAL NOT NULL,
    "зерно_генератора" INTEGER NOT NULL DEFAULT 42,
    "дата_обучения" TEXT NOT NULL DEFAULT (datetime('now')),
    "путь_файла_модели" TEXT,
    "активна" INTEGER NOT NULL DEFAULT 1 CHECK ("активна" IN (0, 1)),
    FOREIGN KEY ("id_задачи") REFERENCES "ЗАДАЧА_ЗМО" ("id_задачи")
        ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS "СПРАВОЧНИК_МЕТРИК" (
    "id_метрики" INTEGER PRIMARY KEY AUTOINCREMENT,
    "код_метрики" TEXT NOT NULL UNIQUE,
    "название" TEXT NOT NULL,
    "направление_оптимизации" TEXT NOT NULL CHECK ("направление_оптимизации" IN ('min', 'max'))
);

CREATE TABLE IF NOT EXISTS "ОЦЕНКА_МОДЕЛИ" (
    "id_оценки" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_модели" INTEGER NOT NULL,
    "id_метрики" INTEGER NOT NULL,
    "выборка" TEXT NOT NULL CHECK ("выборка" IN ('train', 'val', 'test')),
    "значение" REAL NOT NULL,
    UNIQUE ("id_модели", "id_метрики", "выборка"),
    FOREIGN KEY ("id_модели") REFERENCES "МОДЕЛЬ" ("id_модели")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_метрики") REFERENCES "СПРАВОЧНИК_МЕТРИК" ("id_метрики")
        ON UPDATE CASCADE ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS "ПРИЗНАКИ_МОДЕЛИ" (
    "id_модели" INTEGER NOT NULL,
    "id_признака" INTEGER NOT NULL,
    "способ_кодирования" TEXT NOT NULL,
    "заполнение_пропусков" TEXT NOT NULL,
    PRIMARY KEY ("id_модели", "id_признака"),
    FOREIGN KEY ("id_модели") REFERENCES "МОДЕЛЬ" ("id_модели")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_признака") REFERENCES "ПРИЗНАК" ("id_признака")
        ON UPDATE CASCADE ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" (
    "id_веса" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_модели" INTEGER NOT NULL,
    "id_признака" INTEGER NOT NULL,
    "id_значения_справочника" INTEGER,
    "коэффициент_веса" REAL NOT NULL,
    "свободный_член_bias" REAL NOT NULL,
    "важность_признака" REAL NOT NULL,
    FOREIGN KEY ("id_модели") REFERENCES "МОДЕЛЬ" ("id_модели")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_признака") REFERENCES "ПРИЗНАК" ("id_признака")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_значения_справочника") REFERENCES "ЗНАЧЕНИЕ_КАТЕГОРИИ" ("id_значения_справочника")
        ON UPDATE CASCADE ON DELETE SET NULL
);

-- Журнал инференса (связывает Блок 1, Блок 2 и Блок 3)
CREATE TABLE IF NOT EXISTS "ЛОГ_ИНФЕРЕНСА" (
    "id_лога" INTEGER PRIMARY KEY AUTOINCREMENT,
    "id_пользователя" INTEGER NOT NULL,
    "id_модели" INTEGER NOT NULL,
    "id_наблюдения" INTEGER,
    "входные_данные_json" TEXT NOT NULL,
    "предсказание" REAL NOT NULL,
    "вероятности_json" TEXT,
    "время_выполнения_мс" REAL NOT NULL,
    "дата_запроса" TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY ("id_пользователя") REFERENCES "ПОЛЬЗОВАТЕЛЬ" ("id_пользователя")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_модели") REFERENCES "МОДЕЛЬ" ("id_модели")
        ON UPDATE CASCADE ON DELETE CASCADE,
    FOREIGN KEY ("id_наблюдения") REFERENCES "НАБЛЮДЕНИЕ" ("id_наблюдения")
        ON UPDATE CASCADE ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_user_login ON "ПОЛЬЗОВАТЕЛЬ" ("логин");
CREATE INDEX IF NOT EXISTS idx_user_email ON "ПОЛЬЗОВАТЕЛЬ" ("эл_почта");
CREATE INDEX IF NOT EXISTS idx_inference_user ON "ЛОГ_ИНФЕРЕНСА" ("id_пользователя", "дата_запроса");
CREATE INDEX IF NOT EXISTS idx_inference_model ON "ЛОГ_ИНФЕРЕНСА" ("id_модели");
CREATE INDEX IF NOT EXISTS idx_obs_dataset_seqn ON "НАБЛЮДЕНИЕ" ("id_датасета", "seqn");
CREATE INDEX IF NOT EXISTS idx_weights_model ON "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" ("id_модели");
