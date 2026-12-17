"""Сервис генерации пользовательских графиков метрик и диагностики моделей (Matplotlib)."""

import base64
import io
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

CHART_METRICS_REGRESSION = [
    ("metrics_overview", "Сравнение всех метрик (Train vs Test)"),
    ("single_metric", "Отдельная метрика (по итерациям / выборкам)"),
    ("actual_vs_pred", "Фактические vs Предсказанные значения"),
    ("errors_dist", "Ошибки (остатки) модели"),
    ("feature_weights", "Важность признаков (Топ-10)"),
    ("target_dist", "Распределение целевого признака"),
]

CHART_METRICS_CLASSIFICATION = [
    ("metrics_overview", "Сравнение всех метрик (Train vs Test)"),
    ("single_metric", "Отдельная метрика (по итерациям / выборкам)"),
    ("actual_vs_pred", "Матрица ошибок (Confusion Matrix)"),
    ("errors_dist", "Качество по каждому классу (F1 / Precision / Recall)"),
    ("feature_weights", "Важность признаков (Топ-10)"),
    ("target_dist", "Распределение классов целевого признака"),
]

CHART_TYPES = [
    ("bar", "Столбчатая диаграмма (вертикальная)"),
    ("barh", "Горизонтальная столбчатая диаграмма"),
    ("line", "Линейный график"),
    ("scatter", "Точечная диаграмма (Scatter)"),
    ("hist", "Гистограмма распределения"),
    ("pie", "Круговая диаграмма"),
    ("heatmap", "Тепловая карта (Heatmap)"),
]

SINGLE_METRICS_REG = [
    ("MAE", "MAE — средняя абсолютная ошибка"),
    ("RMSE", "RMSE — корень из среднеквадратичной ошибки"),
    ("MSE", "MSE — среднеквадратичная ошибка"),
    ("R2", "R² — коэффициент детерминации"),
]

SINGLE_METRICS_CLF = [
    ("ACCURACY", "Accuracy — общая точность"),
    ("F1_MACRO", "F1 (macro) — сбалансированная F1-мера"),
    ("PRECISION_MACRO", "Precision (macro) — точность"),
    ("RECALL_MACRO", "Recall (macro) — полнота"),
]

BG_FIG = "#0f1c38"
BG_AX = "#0b152c"
GRID_CLR = "#1e3a5f"
TEXT_MAIN = "#f1f5f9"
TEXT_SOFT = "#cbd5e1"
TEXT_TICK = "#94a3b8"
PALETTE = ["#38bdf8", "#6366f1", "#06b6d4", "#22c55e", "#f59e0b", "#a855f7", "#ec4899", "#3b82f6", "#14b8a6", "#eab308"]


def _style_axes(fig, ax, title: str, xlabel: str = "", ylabel: str = ""):
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=TEXT_MAIN, fontsize=12.5, fontweight="bold", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_SOFT, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_SOFT, fontsize=10)
    ax.tick_params(colors=TEXT_TICK, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color(GRID_CLR)
    ax.grid(True, linestyle="--", color=GRID_CLR, alpha=0.55)


def _fig_to_base64(fig) -> str:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _legend_dark(ax):
    leg = ax.legend(facecolor="#0f1d3b", edgecolor=GRID_CLR, labelcolor=TEXT_MAIN, fontsize=9)
    return leg


def render_custom_chart(
    bundle: Dict[str, Any],
    top_weights: List[Dict[str, Any]],
    iterations: List[Dict[str, Any]],
    chart_metric: str = "metrics_overview",
    chart_type: str = "bar",
    single_metric: str = "",
) -> Tuple[str, str]:
    """Строит выбранный пользователем график и возвращает (base64_png, описание)."""
    config = bundle["config"]
    task_type = config["task_type"]
    target = config["target"]
    metrics = bundle["metrics"]

    if not single_metric:
        single_metric = "ACCURACY" if task_type == "classification" else "MAE"

    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    caption = ""

    # ------------------------------------------------------------------
    # 1. Сравнение всех метрик (Train vs Test)
    # ------------------------------------------------------------------
    if chart_metric == "metrics_overview":
        keys = ["ACCURACY", "F1_MACRO", "PRECISION_MACRO", "RECALL_MACRO"] if task_type == "classification" else ["MAE", "MSE", "RMSE", "R2"]
        train_vals = [float(metrics["train"].get(k, 0.0)) for k in keys]
        test_vals = [float(metrics["test"].get(k, 0.0)) for k in keys]
        x = np.arange(len(keys))

        if chart_type == "barh":
            h = 0.35
            b1 = ax.barh(x - h / 2, train_vals, height=h, color="#6366f1", label="Обучение (Train)")
            b2 = ax.barh(x + h / 2, test_vals, height=h, color="#38bdf8", label="Тест (Test)")
            ax.set_yticks(x)
            ax.set_yticklabels(keys)
            ax.bar_label(b1, fmt="%.3f", padding=4, color=TEXT_SOFT, fontsize=8.5)
            ax.bar_label(b2, fmt="%.3f", padding=4, color=TEXT_SOFT, fontsize=8.5)
            _style_axes(fig, ax, f"Метрики модели {target}: Train vs Test", "Значение метрики", "Метрика")
            _legend_dark(ax)
        elif chart_type == "line":
            ax.plot(x, train_vals, marker="o", linewidth=2.4, color="#6366f1", label="Обучение (Train)")
            ax.plot(x, test_vals, marker="s", linewidth=2.4, color="#38bdf8", label="Тест (Test)")
            ax.set_xticks(x)
            ax.set_xticklabels(keys)
            for xi, v1, v2 in zip(x, train_vals, test_vals):
                ax.annotate(f"{v1:.3f}", (xi, v1), textcoords="offset points", xytext=(0, 8), ha="center", color="#a5b4fc", fontsize=8.5)
                ax.annotate(f"{v2:.3f}", (xi, v2), textcoords="offset points", xytext=(0, -14), ha="center", color="#bae6fd", fontsize=8.5)
            _style_axes(fig, ax, f"Метрики модели {target}: Train vs Test", "Метрика", "Значение")
            _legend_dark(ax)
        elif chart_type == "scatter":
            ax.scatter(x, train_vals, s=110, color="#6366f1", label="Обучение (Train)", zorder=4)
            ax.scatter(x, test_vals, s=110, marker="D", color="#38bdf8", label="Тест (Test)", zorder=4)
            ax.set_xticks(x)
            ax.set_xticklabels(keys)
            _style_axes(fig, ax, f"Метрики модели {target}: Train vs Test", "Метрика", "Значение")
            _legend_dark(ax)
        elif chart_type == "pie":
            abs_vals = [max(abs(v), 1e-6) for v in test_vals]
            wedges, texts, autotexts = ax.pie(
                abs_vals, labels=keys, autopct="%1.1f%%", colors=PALETTE[:len(keys)],
                textprops={"color": TEXT_MAIN, "fontsize": 9.5}, startangle=140
            )
            for t in autotexts:
                t.set_color("#060d1f")
                t.set_fontweight("bold")
            fig.patch.set_facecolor(BG_FIG)
            ax.set_facecolor(BG_FIG)
            ax.set_title(f"Соотношение значений метрик (Test) — {target}", color=TEXT_MAIN, fontsize=12.5, fontweight="bold")
        elif chart_type == "heatmap":
            mat = np.array([train_vals, test_vals])
            im = ax.imshow(mat, cmap="Blues", aspect="auto")
            ax.set_xticks(x)
            ax.set_xticklabels(keys)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Train", "Test"])
            for r in range(2):
                for c in range(len(keys)):
                    ax.text(c, r, f"{mat[r, c]:.4f}", ha="center", va="center", color="#ffffff" if mat[r, c] > mat.mean() else "#0f172a", fontweight="bold")
            _style_axes(fig, ax, f"Тепловая карта метрик ({target})")
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
        else:
            # bar / hist fallback -> vertical grouped bar
            w = 0.36
            b1 = ax.bar(x - w / 2, train_vals, width=w, color="#6366f1", label="Обучение (Train)")
            b2 = ax.bar(x + w / 2, test_vals, width=w, color="#38bdf8", label="Тест (Test)")
            ax.set_xticks(x)
            ax.set_xticklabels(keys)
            ax.bar_label(b1, fmt="%.3f", padding=3, color=TEXT_SOFT, fontsize=8.5)
            ax.bar_label(b2, fmt="%.3f", padding=3, color=TEXT_SOFT, fontsize=8.5)
            _style_axes(fig, ax, f"Метрики модели {target}: Train vs Test", "Метрика", "Значение")
            _legend_dark(ax)

        caption = "Сравнение основных метрик качества на обучающей и тестовой выборках позволяет оценить точность и наличие переобучения."

    # ------------------------------------------------------------------
    # 2. Отдельная выбранная метрика (по итерациям из БД или Train vs Test)
    # ------------------------------------------------------------------
    elif chart_metric == "single_metric":
        iter_labels = []
        iter_train = []
        iter_test = []
        for it in iterations:
            t_val = it["metrics_test"].get(single_metric)
            tr_val = it["metrics_train"].get(single_metric)
            if t_val is not None:
                short_name = it["code"] + (" ★" if it["active"] else "")
                iter_labels.append(short_name)
                iter_train.append(float(tr_val) if tr_val is not None else float(t_val))
                iter_test.append(float(t_val))

        if not iter_labels:
            iter_labels = [config["iteration_code"]]
            iter_train = [float(metrics["train"].get(single_metric, 0.0))]
            iter_test = [float(metrics["test"].get(single_metric, 0.0))]

        x = np.arange(len(iter_labels))
        if chart_type == "line":
            ax.plot(x, iter_train, marker="o", linewidth=2.5, color="#6366f1", label=f"{single_metric} (Train)")
            ax.plot(x, iter_test, marker="s", linewidth=2.5, color="#38bdf8", label=f"{single_metric} (Test)")
            ax.set_xticks(x)
            ax.set_xticklabels(iter_labels, rotation=15, ha="right")
            for xi, v in zip(x, iter_test):
                ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", color="#bae6fd", fontsize=8.5)
            _style_axes(fig, ax, f"Динамика метрики {single_metric} по итерациям ({target})", "Итерация модели", single_metric)
            _legend_dark(ax)
        elif chart_type == "barh":
            h = 0.35
            b1 = ax.barh(x - h / 2, iter_train, height=h, color="#6366f1", label="Train")
            b2 = ax.barh(x + h / 2, iter_test, height=h, color="#38bdf8", label="Test")
            ax.set_yticks(x)
            ax.set_yticklabels(iter_labels)
            ax.bar_label(b1, fmt="%.4f", padding=4, color=TEXT_SOFT, fontsize=8.5)
            ax.bar_label(b2, fmt="%.4f", padding=4, color=TEXT_SOFT, fontsize=8.5)
            _style_axes(fig, ax, f"Метрика {single_metric} по итерациям ({target})", single_metric, "Итерация")
            _legend_dark(ax)
        elif chart_type == "scatter":
            ax.scatter(x, iter_train, s=110, color="#6366f1", label="Train", zorder=4)
            ax.scatter(x, iter_test, s=110, marker="D", color="#38bdf8", label="Test", zorder=4)
            ax.set_xticks(x)
            ax.set_xticklabels(iter_labels, rotation=15, ha="right")
            _style_axes(fig, ax, f"Метрика {single_metric} по итерациям ({target})", "Итерация", single_metric)
            _legend_dark(ax)
        elif chart_type == "pie":
            vals = [max(abs(v), 1e-6) for v in iter_test]
            ax.pie(vals, labels=iter_labels, autopct="%1.1f%%", colors=PALETTE[:len(vals)], textprops={"color": TEXT_MAIN, "fontsize": 9})
            fig.patch.set_facecolor(BG_FIG)
            ax.set_facecolor(BG_FIG)
            ax.set_title(f"Доли значения {single_metric} (Test) по итерациям", color=TEXT_MAIN, fontsize=12, fontweight="bold")
        elif chart_type == "heatmap":
            mat = np.array([iter_train, iter_test])
            im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(x)
            ax.set_xticklabels(iter_labels, rotation=15, ha="right")
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Train", "Test"])
            for r in range(2):
                for c in range(len(iter_labels)):
                    ax.text(c, r, f"{mat[r, c]:.4f}", ha="center", va="center", color="#0f172a", fontweight="bold")
            _style_axes(fig, ax, f"Тепловая карта метрики {single_metric} ({target})")
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
        else:
            w = 0.35
            b1 = ax.bar(x - w / 2, iter_train, width=w, color="#6366f1", label="Train")
            b2 = ax.bar(x + w / 2, iter_test, width=w, color="#38bdf8", label="Test")
            ax.set_xticks(x)
            ax.set_xticklabels(iter_labels, rotation=15, ha="right")
            ax.bar_label(b1, fmt="%.4f", padding=3, color=TEXT_SOFT, fontsize=8.5)
            ax.bar_label(b2, fmt="%.4f", padding=3, color=TEXT_SOFT, fontsize=8.5)
            _style_axes(fig, ax, f"Метрика {single_metric} по итерациям ({target})", "Итерация модели", single_metric)
            _legend_dark(ax)

        caption = f"Отображена выбранная метрика {single_metric} на обучающей и тестовой выборках по всем сохранённым итерациям модели (★ — активная модель)."

    # ------------------------------------------------------------------
    # 3. Факт vs Прогноз (регрессия) / Матрица ошибок (классификация)
    # ------------------------------------------------------------------
    elif chart_metric == "actual_vs_pred":
        y_test = np.asarray(bundle["y_test"])
        pred_test = np.asarray(bundle["pred_test"])

        if task_type == "classification":
            classes = sorted(list(set(y_test.tolist()) | set(pred_test.tolist())))
            cm = confusion_matrix(y_test, pred_test, labels=classes)
            labels = [f"Ур. {c}" for c in classes]

            if chart_type in ("heatmap", "scatter", "hist"):
                im = ax.imshow(cm, cmap="Blues", aspect="auto")
                ax.set_xticks(np.arange(len(labels)))
                ax.set_xticklabels(labels)
                ax.set_yticks(np.arange(len(labels)))
                ax.set_yticklabels(labels)
                thresh = cm.max() / 2.0
                for i in range(len(labels)):
                    for j in range(len(labels)):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                                color="#ffffff" if cm[i, j] > thresh else "#0f172a", fontweight="bold")
                _style_axes(fig, ax, f"Матрица ошибок ({target}, Test)", "Предсказанный класс", "Фактический класс")
                ax.grid(False)
                fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
            elif chart_type == "pie":
                correct = int(np.trace(cm))
                wrong = int(cm.sum() - correct)
                ax.pie([correct, wrong], labels=["Верно", "Ошибочно"], autopct="%1.1f%%",
                       colors=["#22c55e", "#ef4444"], textprops={"color": TEXT_MAIN, "fontsize": 10}, startangle=90)
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Доля верных и ошибочных предсказаний ({target})", color=TEXT_MAIN, fontsize=12.5, fontweight="bold")
            else:
                diag = np.diag(cm)
                totals = cm.sum(axis=1)
                wrong_cls = totals - diag
                x = np.arange(len(labels))
                if chart_type == "barh":
                    ax.barh(x, diag, color="#22c55e", label="Верно")
                    ax.barh(x, wrong_cls, left=diag, color="#ef4444", alpha=0.8, label="Ошибки")
                    ax.set_yticks(x)
                    ax.set_yticklabels(labels)
                    _style_axes(fig, ax, f"Верные и ошибочные ответы по классам ({target})", "Наблюдения", "Класс")
                elif chart_type == "line":
                    acc_per_cls = np.divide(diag, np.maximum(totals, 1))
                    ax.plot(x, acc_per_cls, marker="o", linewidth=2.5, color="#38bdf8", label="Точность класса")
                    ax.set_xticks(x)
                    ax.set_xticklabels(labels)
                    _style_axes(fig, ax, f"Доля верных предсказаний по классам ({target})", "Класс", "Точность (Recall)")
                else:
                    ax.bar(x, diag, color="#22c55e", label="Верно")
                    ax.bar(x, wrong_cls, bottom=diag, color="#ef4444", alpha=0.8, label="Ошибки")
                    ax.set_xticks(x)
                    ax.set_xticklabels(labels)
                    _style_axes(fig, ax, f"Верные и ошибочные ответы по классам ({target})", "Класс", "Наблюдения")
                _legend_dark(ax)

            caption = "Матрица ошибок показывает, какие уровни образования модель распознаёт точно, а какие чаще путает между собой."
        else:
            # Regression: actual vs predicted
            mn = float(min(y_test.min(), pred_test.min()))
            mx = float(max(y_test.max(), pred_test.max()))

            if chart_type == "heatmap":
                h = ax.hist2d(y_test, pred_test, bins=22, cmap="Blues")
                ax.plot([mn, mx], [mn, mx], "--", color="#f59e0b", linewidth=1.8, label="Идеальный прогноз (y = x)")
                _style_axes(fig, ax, f"Плотность: Факт vs Прогноз ({target})", "Фактическое значение", "Предсказание модели")
                _legend_dark(ax)
                fig.colorbar(h[3], ax=ax, fraction=0.04, pad=0.04)
            elif chart_type in ("bar", "barh", "line"):
                # Binned mean actual vs predicted across 6 bins
                order = np.argsort(y_test)
                chunks = np.array_split(order, 6)
                lbls = [f"Гр. {i+1}" for i in range(len(chunks))]
                mean_act = [float(y_test[c].mean()) for c in chunks]
                mean_prd = [float(pred_test[c].mean()) for c in chunks]
                x = np.arange(len(chunks))
                if chart_type == "line":
                    ax.plot(x, mean_act, marker="o", linewidth=2.4, color="#38bdf8", label="Средний факт")
                    ax.plot(x, mean_prd, marker="s", linewidth=2.4, color="#f59e0b", label="Средний прогноз")
                    ax.set_xticks(x)
                    ax.set_xticklabels(lbls)
                    _style_axes(fig, ax, f"Факт vs Прогноз по 6 квантильным группам ({target})", "Группа по возрастанию факта", target)
                elif chart_type == "barh":
                    h = 0.35
                    ax.barh(x - h / 2, mean_act, height=h, color="#38bdf8", label="Средний факт")
                    ax.barh(x + h / 2, mean_prd, height=h, color="#f59e0b", label="Средний прогноз")
                    ax.set_yticks(x)
                    ax.set_yticklabels(lbls)
                    _style_axes(fig, ax, f"Факт vs Прогноз по группам ({target})", target, "Квантильная группа")
                else:
                    w = 0.35
                    ax.bar(x - w / 2, mean_act, width=w, color="#38bdf8", label="Средний факт")
                    ax.bar(x + w / 2, mean_prd, width=w, color="#f59e0b", label="Средний прогноз")
                    ax.set_xticks(x)
                    ax.set_xticklabels(lbls)
                    _style_axes(fig, ax, f"Факт vs Прогноз по группам ({target})", "Квантильная группа", target)
                _legend_dark(ax)
            elif chart_type == "hist":
                ax.hist(y_test, bins=24, alpha=0.65, color="#38bdf8", label="Фактические значения")
                ax.hist(pred_test, bins=24, alpha=0.65, color="#f59e0b", label="Предсказания модели")
                _style_axes(fig, ax, f"Сравнение распределений: Факт и Прогноз ({target})", target, "Количество")
                _legend_dark(ax)
            elif chart_type == "pie":
                abs_err = np.abs(y_test - pred_test)
                mae = float(metrics["test"]["MAE"])
                good = int((abs_err <= mae).sum())
                bad = int((abs_err > mae).sum())
                ax.pie([good, bad], labels=[f"Ошибка ≤ MAE ({mae:.2f})", f"Ошибка > MAE"], autopct="%1.1f%%",
                       colors=["#22c55e", "#f59e0b"], textprops={"color": TEXT_MAIN, "fontsize": 10}, startangle=90)
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Доля прогнозов с ошибкой в пределах MAE ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
            else:
                ax.scatter(y_test, pred_test, alpha=0.45, s=24, color="#38bdf8", edgecolors="none", label="Тестовые наблюдения")
                ax.plot([mn, mx], [mn, mx], "--", color="#f59e0b", linewidth=2.0, label="Идеальный прогноз (y = x)")
                _style_axes(fig, ax, f"Фактические vs Предсказанные значения ({target})", "Фактическое значение", "Предсказание модели")
                _legend_dark(ax)

            caption = "Чем ближе точки к пунктирной диагонали y = x, тем точнее прогнозы модели на тестовой выборке."

    # ------------------------------------------------------------------
    # 4. Ошибки/остатки (регрессия) / Метрики по классам (классификация)
    # ------------------------------------------------------------------
    elif chart_metric == "errors_dist":
        y_test = np.asarray(bundle["y_test"])
        pred_test = np.asarray(bundle["pred_test"])

        if task_type == "classification":
            classes = sorted(list(set(y_test.tolist())))
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, pred_test, labels=classes, zero_division=0)
            labels = [f"Ур. {c}" for c in classes]
            x = np.arange(len(labels))

            if chart_type == "line":
                ax.plot(x, prec, marker="o", linewidth=2.2, color="#6366f1", label="Precision")
                ax.plot(x, rec, marker="s", linewidth=2.2, color="#22c55e", label="Recall")
                ax.plot(x, f1, marker="^", linewidth=2.5, color="#38bdf8", label="F1-score")
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                _style_axes(fig, ax, f"Precision / Recall / F1 по классам ({target})", "Класс", "Значение")
                _legend_dark(ax)
            elif chart_type == "barh":
                h = 0.26
                ax.barh(x - h, prec, height=h, color="#6366f1", label="Precision")
                ax.barh(x, rec, height=h, color="#22c55e", label="Recall")
                ax.barh(x + h, f1, height=h, color="#38bdf8", label="F1-score")
                ax.set_yticks(x)
                ax.set_yticklabels(labels)
                _style_axes(fig, ax, f"Качество по классам ({target})", "Значение", "Класс")
                _legend_dark(ax)
            elif chart_type == "heatmap":
                mat = np.vstack([prec, rec, f1])
                im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_yticks([0, 1, 2])
                ax.set_yticklabels(["Precision", "Recall", "F1"])
                for r in range(3):
                    for c in range(len(labels)):
                        ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="#0f172a", fontweight="bold")
                _style_axes(fig, ax, f"Тепловая карта метрик по классам ({target})")
                ax.grid(False)
                fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
            elif chart_type == "pie":
                vals = [max(float(v), 1e-6) for v in f1]
                ax.pie(vals, labels=labels, autopct="%1.1f%%", colors=PALETTE[:len(labels)], textprops={"color": TEXT_MAIN, "fontsize": 9.5})
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Относительный вклад F1-меры по классам ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
            else:
                w = 0.26
                ax.bar(x - w, prec, width=w, color="#6366f1", label="Precision")
                ax.bar(x, rec, width=w, color="#22c55e", label="Recall")
                ax.bar(x + w, f1, width=w, color="#38bdf8", label="F1-score")
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                _style_axes(fig, ax, f"Precision / Recall / F1 по классам ({target})", "Класс", "Значение")
                _legend_dark(ax)

            caption = "Показывает качество классификации отдельно для каждого из 5 уровней образования."
        else:
            residuals = y_test - pred_test
            if chart_type == "scatter":
                ax.scatter(pred_test, residuals, alpha=0.45, s=22, color="#38bdf8", edgecolors="none")
                ax.axhline(0, linestyle="--", color="#f59e0b", linewidth=1.8)
                _style_axes(fig, ax, f"Остатки (Факт − Прогноз) vs Прогноз ({target})", "Предсказание модели", "Остаток (ошибка)")
            elif chart_type == "line":
                sorted_res = np.sort(residuals)
                ax.plot(np.arange(len(sorted_res)), sorted_res, color="#38bdf8", linewidth=2.0)
                ax.axhline(0, linestyle="--", color="#f59e0b", linewidth=1.6)
                _style_axes(fig, ax, f"Отсортированные ошибки модели ({target})", "Номер наблюдения (Test)", "Остаток")
            elif chart_type == "pie":
                under = int((residuals > 0).sum())
                over = int((residuals <= 0).sum())
                ax.pie([under, over], labels=["Занижение (Факт > Прогноз)", "Завышение (Прогноз ≥ Факт)"],
                       autopct="%1.1f%%", colors=["#38bdf8", "#6366f1"], textprops={"color": TEXT_MAIN, "fontsize": 9.5})
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Баланс знаков ошибок ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
            elif chart_type == "heatmap":
                h = ax.hist2d(pred_test, residuals, bins=22, cmap="coolwarm")
                ax.axhline(0, linestyle="--", color="#ffffff", linewidth=1.5)
                _style_axes(fig, ax, f"Плотность остатков ({target})", "Предсказание", "Остаток")
                fig.colorbar(h[3], ax=ax, fraction=0.04, pad=0.04)
            else:
                # hist / bar / barh
                orientation = "horizontal" if chart_type == "barh" else "vertical"
                ax.hist(residuals, bins=28, color="#38bdf8", edgecolor=BG_FIG, alpha=0.88, orientation=orientation)
                if orientation == "horizontal":
                    ax.axhline(0, linestyle="--", color="#f59e0b", linewidth=1.8)
                    _style_axes(fig, ax, f"Распределение остатков модели ({target})", "Количество", "Ошибка (Факт − Прогноз)")
                else:
                    ax.axvline(0, linestyle="--", color="#f59e0b", linewidth=1.8)
                    _style_axes(fig, ax, f"Распределение остатков модели ({target})", "Ошибка (Факт − Прогноз)", "Количество наблюдений")

            caption = "Распределение остатков показывает, смещена ли модель (в идеале ошибки симметрично сосредоточены вокруг нуля)."

    # ------------------------------------------------------------------
    # 5. Важность признаков (Топ-10 весов из БД)
    # ------------------------------------------------------------------
    elif chart_metric == "feature_weights":
        items = top_weights[:10]
        labels = [it["label"][:34] + ("…" if len(it["label"]) > 34 else "") for it in items]
        imps = [float(it["importance"]) for it in items]
        weights = [float(it["weight"]) for it in items]
        x = np.arange(len(labels))

        if chart_type == "bar":
            colors = ["#22c55e" if w >= 0 else "#ef4444" for w in weights]
            ax.bar(x, weights, color=colors, alpha=0.9)
            ax.axhline(0, color=TEXT_TICK, linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.2)
            _style_axes(fig, ax, f"Топ-10 весов признаков ({target})", "Признак", "Коэффициент веса")
        elif chart_type == "line":
            ax.plot(x, imps, marker="o", linewidth=2.4, color="#38bdf8")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.2)
            _style_axes(fig, ax, f"Важность признаков (Топ-10, {target})", "Признак", "Важность")
        elif chart_type == "scatter":
            colors = ["#22c55e" if w >= 0 else "#ef4444" for w in weights]
            ax.scatter(x, weights, s=110, c=colors, zorder=4)
            ax.axhline(0, linestyle="--", color=TEXT_TICK, linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.2)
            _style_axes(fig, ax, f"Коэффициенты признаков (Топ-10, {target})", "Признак", "Вес")
        elif chart_type == "pie":
            top8_l = labels[:8]
            top8_v = [max(v, 1e-6) for v in imps[:8]]
            ax.pie(top8_v, labels=top8_l, autopct="%1.1f%%", colors=PALETTE[:len(top8_v)], textprops={"color": TEXT_MAIN, "fontsize": 8.2})
            fig.patch.set_facecolor(BG_FIG)
            ax.set_facecolor(BG_FIG)
            ax.set_title(f"Доля вклада Топ-8 признаков ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
        elif chart_type == "heatmap":
            mat = np.array([imps])
            im = ax.imshow(mat, cmap="Blues", aspect="auto")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.2)
            ax.set_yticks([0])
            ax.set_yticklabels(["Важность"])
            for c in range(len(labels)):
                ax.text(c, 0, f"{imps[c]:.2f}", ha="center", va="center", color="#ffffff" if imps[c] > np.mean(imps) else "#0f172a", fontsize=8.5, fontweight="bold")
            _style_axes(fig, ax, f"Тепловая карта важности признаков ({target})")
            ax.grid(False)
        else:
            # barh / hist default -> horizontal bar (most readable for feature names)
            colors = ["#22c55e" if w >= 0 else "#ef4444" for w in weights[::-1]]
            ax.barh(x, weights[::-1], color=colors, alpha=0.9)
            ax.axvline(0, color=TEXT_TICK, linewidth=1)
            ax.set_yticks(x)
            ax.set_yticklabels(labels[::-1], fontsize=8.8)
            _style_axes(fig, ax, f"Топ-10 весов признаков ({target})", "Коэффициент / важность", "")

        caption = "Показаны признаки с наибольшим влиянием на прогноз модели (зелёный — положительный вклад, красный — отрицательный)."

    # ------------------------------------------------------------------
    # 6. Распределение целевого признака
    # ------------------------------------------------------------------
    else:
        series = bundle["data"][target].dropna()
        if task_type == "classification":
            counts = series.astype(int).value_counts().sort_index()
            labels = [f"Уровень {k}" for k in counts.index]
            vals = counts.values
            x = np.arange(len(labels))

            if chart_type == "pie":
                ax.pie(vals, labels=labels, autopct="%1.1f%%", colors=PALETTE[:len(vals)], textprops={"color": TEXT_MAIN, "fontsize": 9.5})
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Доли классов целевого признака ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
            elif chart_type == "barh":
                bars = ax.barh(x, vals, color="#38bdf8", alpha=0.88)
                ax.set_yticks(x)
                ax.set_yticklabels(labels)
                ax.bar_label(bars, padding=4, color=TEXT_SOFT, fontsize=9)
                _style_axes(fig, ax, f"Распределение классов ({target})", "Количество наблюдений", "")
            elif chart_type == "line":
                ax.plot(x, vals, marker="o", linewidth=2.5, color="#38bdf8")
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                _style_axes(fig, ax, f"Распределение классов ({target})", "Класс", "Количество")
            else:
                bars = ax.bar(x, vals, color="#38bdf8", edgecolor=BG_FIG, alpha=0.88, width=0.55)
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.bar_label(bars, padding=3, color=TEXT_SOFT, fontsize=9)
                _style_axes(fig, ax, f"Распределение целевого признака ({target})", "Категория", "Количество наблюдений")
        else:
            if chart_type == "line":
                counts, edges = np.histogram(series, bins=20)
                centers = 0.5 * (edges[:-1] + edges[1:])
                ax.plot(centers, counts, marker="o", linewidth=2.2, color="#38bdf8")
                ax.fill_between(centers, counts, color="#38bdf8", alpha=0.18)
                _style_axes(fig, ax, f"Распределение целевого признака ({target})", target, "Количество")
            elif chart_type == "barh":
                ax.hist(series, bins=22, color="#38bdf8", edgecolor=BG_FIG, alpha=0.88, orientation="horizontal")
                _style_axes(fig, ax, f"Распределение целевого признака ({target})", "Количество", target)
            elif chart_type == "pie":
                counts, edges = np.histogram(series, bins=5)
                lbls = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]
                ax.pie(counts, labels=lbls, autopct="%1.1f%%", colors=PALETTE[:5], textprops={"color": TEXT_MAIN, "fontsize": 9.5})
                fig.patch.set_facecolor(BG_FIG)
                ax.set_facecolor(BG_FIG)
                ax.set_title(f"Распределение по интервалам ({target})", color=TEXT_MAIN, fontsize=12, fontweight="bold")
            else:
                ax.hist(series, bins=25, color="#38bdf8", edgecolor=BG_FIG, alpha=0.88)
                _style_axes(fig, ax, f"Распределение целевого признака ({target})", target, "Количество наблюдений")

        caption = f"Распределение значений целевого признака {target} по всем доступным наблюдениям датасета."

    return _fig_to_base64(fig), caption
