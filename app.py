"""Веб-приложение Flask для задач линейной регрессии NHANES (PHQ-9 и INDFMPIR)."""

import base64
import io
import os
import secrets
from functools import wraps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import (
    Flask,
    abort,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from db import (
    DB_PATH,
    FEATURE_META,
    authenticate_user,
    create_user,
    format_inputs_readable,
    get_all_users_with_stats,
    get_connection,
    get_inference_history,
    get_user_by_id,
    log_inference,
    seed_reference_data,
    set_user_role,
)
from ml_service import (
    CATEGORICAL_COLUMNS,
    PROJECTS,
    build_and_save_model,
    get_project_bundle,
    get_test_questions,
    predict_from_form,
)

from pipeline import (
    DATASET_FILE,
    DICTIONARY_FILE,
    MERGED_RAW_FILE,
    PHQ9_SCORED_FILE,
    SUMMARY_FILE,
    run_data_pipeline,
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

SECTIONS = {
    "iad": "Интеллектуальный анализ данных",
    "factors": "Факторы и гипотезы",
    "model": "Модель",
    "evaluation": "Оценка",
    "interpretation": "Интерпретация",
}

_INITIALIZED = False


REQUIRED_OUTPUT_FILES = (
    DICTIONARY_FILE,
    SUMMARY_FILE,
    MERGED_RAW_FILE,
    DATASET_FILE,
    PHQ9_SCORED_FILE,
)


def ensure_initialized():
    """Запускает пайплайн данных при отсутствии выходных файлов, инициализирует БД и обучает модели."""
    global _INITIALIZED
    if _INITIALIZED:
        return

    if not all(file_path.exists() for file_path in REQUIRED_OUTPUT_FILES):
        run_data_pipeline(force_plots=False)

    # seed_reference_data идемпотентен: создаст БД при отсутствии или дозаполнит новые задачи/метрики
    seed_reference_data(load_observations=not DB_PATH.exists())
    for code, cfg in PROJECTS.items():
        ext = "logistic_regression" if cfg["task_type"] == "classification" else "linear_regression"
        model_file = DB_PATH.parent.parent / "models" / f"{code}_{ext}.joblib"
        if not model_file.exists():
            build_and_save_model(code)

    _INITIALIZED = True


@app.before_request
def _before_request():
    ensure_initialized()


def _get_current_user():
    uid = session.get("user_id")
    if uid is None:
        return None
    user = get_user_by_id(uid)
    if user is None or not user.get("active"):
        session.clear()
        return None
    return user


@app.context_processor
def inject_current_user():
    return {"current_user": _get_current_user()}


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if _get_current_user() is None:
            flash("Для доступа к этому разделу необходимо войти в систему.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = _get_current_user()
        if user is None:
            flash("Для доступа к админ-панели необходимо войти в систему.", "warning")
            return redirect(url_for("login", next=request.path))
        if user["role_code"] != "admin":
            flash("Доступ разрешён только администраторам.", "error")
            return redirect(url_for("home"))
        return view(*args, **kwargs)

    return wrapped


def create_histogram(series, title, is_categorical: bool = False):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    fig.patch.set_facecolor("#0f1c38")
    ax.set_facecolor("#0b152c")

    if is_categorical:
        counts = series.dropna().astype(int).value_counts().sort_index()
        bars = ax.bar([f"Уровень {k}" for k in counts.index], counts.values, color="#38bdf8", edgecolor="#0f1c38", alpha=0.88, width=0.55)
        ax.bar_label(bars, padding=3, color="#cbd5e1", fontsize=9)
        ax.set_xlabel("Категория уровня образования (DMDEDUC2)", color="#cbd5e1", fontsize=10)
    else:
        ax.hist(series.dropna(), bins=25, color="#38bdf8", edgecolor="#0f1c38", alpha=0.88)
        ax.set_xlabel("Значение целевого признака", color="#cbd5e1", fontsize=10)

    ax.set_title(title, color="#f1f5f9", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Количество наблюдений", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#1e3a5f")
    ax.grid(axis="y", linestyle="--", color="#1e3a5f", alpha=0.6)
    fig.tight_layout()

    image_buffer = io.BytesIO()
    fig.savefig(image_buffer, format="png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(image_buffer.getvalue()).decode("ascii")


def get_top_weights(model_id: int, limit: int = 12):
    with get_connection() as conn:
        rows = conn.execute(
            'SELECT p."код_признака", z."расшифровка", w."коэффициент_веса", w."важность_признака" '
            'FROM "ВЕСА_И_ВАЖНОСТЬ_ПРИЗНАКОВ" w '
            'JOIN "ПРИЗНАК" p ON p."id_признака" = w."id_признака" '
            'LEFT JOIN "ЗНАЧЕНИЕ_КАТЕГОРИИ" z ON z."id_значения_справочника" = w."id_значения_справочника" '
            'WHERE w."id_модели" = ? '
            'ORDER BY w."важность_признака" DESC '
            'LIMIT ?',
            (model_id, limit),
        ).fetchall()
    result = []
    for r in rows:
        code = r["код_признака"]
        base_name = FEATURE_META.get(code, {}).get("name", code)
        label = f"{base_name} ({r['расшифровка']})" if r["расшифровка"] else base_name
        result.append({
            "code": code,
            "label": label,
            "weight": r["коэффициент_веса"],
            "importance": r["важность_признака"],
        })
    return result


# ============================================================================
# Маршруты авторизации и регистрации
# ============================================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if _get_current_user() is not None:
        return redirect(url_for("home"))

    form_values = {"login": "", "email": ""}
    if request.method == "POST":
        login_val = request.form.get("login", "").strip()
        email_val = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        password_confirm = request.form.get("password_confirm", "")
        form_values = {"login": login_val, "email": email_val}

        if password != password_confirm:
            flash("Пароли не совпадают.", "error")
            return render_template("register.html", form=form_values)

        ok, msg, user_id = create_user(login_val, email_val, password, role_code="user")
        if not ok:
            flash(msg, "error")
            return render_template("register.html", form=form_values)

        session["user_id"] = user_id
        flash("Регистрация успешно завершена! Добро пожаловать.", "success")
        return redirect(url_for("home"))

    return render_template("register.html", form=form_values)


@app.route("/login", methods=["GET", "POST"])
def login():
    if _get_current_user() is not None:
        return redirect(url_for("home"))

    next_url = request.args.get("next") or request.form.get("next") or ""
    login_val = ""

    if request.method == "POST":
        login_val = request.form.get("login", "").strip()
        password = request.form.get("password", "")
        user = authenticate_user(login_val, password)
        if not user:
            flash("Неверный логин/email или пароль.", "error")
            return render_template("login.html", login_val=login_val, next_url=next_url)

        session["user_id"] = user["id"]
        flash(f"Вы вошли как {user['login']}.", "success")
        if next_url and next_url.startswith("/"):
            return redirect(next_url)
        return redirect(url_for("home"))

    return render_template("login.html", login_val=login_val, next_url=next_url)


@app.route("/logout")
def logout():
    session.clear()
    flash("Вы вышли из аккаунта.", "info")
    return redirect(url_for("home"))


# ============================================================================
# Главная страница и личная история прогнозов (доступна всем, включая админов)
# ============================================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/history")
@login_required
def history():
    user = _get_current_user()
    records = get_inference_history(user["id"], is_admin=False, limit=100)
    for rec in records:
        rec["readable_inputs"] = format_inputs_readable(rec["inputs"])
    return render_template("history.html", records=records)


# ============================================================================
# Админ-панель
# ============================================================================

@app.route("/admin")
@admin_required
def admin_panel():
    users = get_all_users_with_stats()
    return render_template("admin.html", users=users)


@app.route("/admin/user/<int:user_id>")
@admin_required
def admin_user_detail(user_id):
    target_user = get_user_by_id(user_id)
    if target_user is None:
        abort(404)

    records = get_inference_history(user_id, is_admin=False, limit=200)
    for rec in records:
        rec["readable_inputs"] = format_inputs_readable(rec["inputs"])

    return render_template(
        "admin_user.html",
        target_user=target_user,
        records=records,
    )


@app.route("/admin/user/<int:user_id>/role", methods=["POST"])
@admin_required
def admin_change_role(user_id):
    current = _get_current_user()
    if not current.get("is_superadmin"):
        flash("Только главный администратор может назначать и снимать администраторов.", "error")
        return redirect(url_for("admin_panel"))

    new_role = request.form.get("role", "").strip()
    ok, msg = set_user_role(user_id, new_role)
    flash(msg, "success" if ok else "error")

    next_url = request.form.get("next", "")
    if next_url and next_url.startswith("/"):
        return redirect(next_url)
    return redirect(url_for("admin_panel"))


# ============================================================================
# Разделы проектов и интерактивные тесты линейной регрессии
# ============================================================================

@app.route("/<project_code>")
def project_home(project_code):
    if project_code not in PROJECTS:
        abort(404)
    return redirect(url_for("project_section", project_code=project_code, section="iad"))


@app.route("/<project_code>/test", methods=["GET", "POST"])
@login_required
def project_test(project_code):
    if project_code not in PROJECTS:
        abort(404)

    bundle = get_project_bundle(project_code)
    config = bundle["config"]
    questions = get_test_questions(project_code)

    form_values = {q["column"]: str(q["default"]) for q in questions}
    prediction_result = None
    auto_start = False

    if request.method == "POST":
        form_values = {q["column"]: request.form.get(q["column"], "") for q in questions}
        result, errors = predict_from_form(project_code, form_values)
        if errors:
            auto_start = True
            for err in errors:
                flash(err, "error")
        else:
            log_id = log_inference(
                user_id=session["user_id"],
                model_id=result["model_id"],
                input_data=result["cleaned_inputs"],
                prediction=result["prediction"],
                elapsed_ms=result["elapsed_ms"],
                probabilities=result.get("probabilities"),
            )
            result["log_id"] = log_id
            prediction_result = result
            flash("Прогноз рассчитан и сохранён в вашей истории.", "success")

    return render_template(
        "test.html",
        title=config["title"],
        subtitle=config["subtitle"],
        target=config["target"],
        target_name=config["target_name"],
        task_type=config["task_type"],
        project_code=project_code,
        sections=SECTIONS,
        questions=questions,
        form_values=form_values,
        result=prediction_result,
        metrics=bundle["metrics"],
        auto_start=auto_start,
    )


@app.route("/<project_code>/<section>")
def project_section(project_code, section):
    if project_code not in PROJECTS or section not in SECTIONS:
        abort(404)

    bundle = get_project_bundle(project_code)
    config = bundle["config"]
    data = bundle["data"]
    metrics = bundle["metrics"]
    target = config["target"]

    features = [
        {
            "column": col,
            "name": FEATURE_META.get(col, {}).get("name", col),
            "description": FEATURE_META.get(col, {}).get("description", ""),
            "kind": "Категориальный" if col in CATEGORICAL_COLUMNS else "Количественный",
        }
        for col in bundle["feature_columns"]
    ]

    chart = None
    if section == "iad":
        chart = create_histogram(
            data[target],
            f"Распределение целевого признака: {target}",
            is_categorical=(config["task_type"] == "classification"),
        )

    top_weights = get_top_weights(bundle["model_id"], limit=12) if section in ("model", "interpretation") else []

    return render_template(
        "project_section.html",
        title=config["title"],
        subtitle=config["subtitle"],
        target=target,
        target_name=config["target_name"],
        project_code=project_code,
        section=section,
        section_title=SECTIONS[section],
        sections=SECTIONS,
        metrics=metrics,
        features=features,
        chart=chart,
        top_weights=top_weights,
        target_mean=metrics["target_mean"],
        target_median=metrics["target_median"],
        task_type=config["task_type"]
    )


if __name__ == "__main__":
    ensure_initialized()
    app.run(debug=True)
