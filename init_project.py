"""Скрипт инициализации базы данных и обучения базовых моделей (регрессия и классификация)."""

from db import DB_PATH, get_database_summary, seed_reference_data
from ml_service import build_and_save_model


def main():
    print(f"Инициализация БД: {DB_PATH}")
    dataset_id = seed_reference_data(load_observations=True)
    print(f"Датасет загружен (id_датасета={dataset_id}).")

    for code in ("GT", "VN", "EDU"):
        bundle = build_and_save_model(code)
        m = bundle["metrics"]
        if bundle["config"]["task_type"] == "classification":
            print(
                f"Модель {code} ({bundle['config']['target']}): "
                f"id_модели={bundle['model_id']}, "
                f"Acc={m['accuracy']:.4f}, F1={m['f1_macro']:.4f}"
            )
        else:
            print(
                f"Модель {code} ({bundle['config']['target']}): "
                f"id_модели={bundle['model_id']}, "
                f"MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}, R2={m['r2']:.4f}"
            )

    summary = get_database_summary()
    print("\nСводка по таблицам БД (16 таблиц):")
    for t in summary["tables"]:
        print(f"  - {t['name']}: {t['count']} записей")


if __name__ == "__main__":
    main()
