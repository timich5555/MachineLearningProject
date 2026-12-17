"""Веб-приложение Flask для задач машинного обучения NHANES (PHQ-9, INDFMPIR и DMDEDUC2)."""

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

from charts_service import (
    CHART_METRICS_CLASSIFICATION,
    CHART_METRICS_REGRESSION,
    CHART_TYPES,
    SINGLE_METRICS_CLF,
    SINGLE_METRICS_REG,
    render_custom_chart,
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
    ALGORITHMS_BY_TASK,
    CATEGORICAL_COLUMNS,
    DEFAULT_SCALER_BY_TASK,
    PROJECTS,
    SCALERS,
    activate_model_by_id,
    build_and_save_model,
    get_all_models_with_metrics,
    get_model_iterations_for_task,
    get_project_bundle,
    get_test_questions,
    predict_from_form,
    train_custom_model,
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
    "charts": "Графики и метрики",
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


def superadmin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = _get_current_user()
        if user is None:
            flash("Необходимо войти в систему.", "warning")
            return redirect(url_for("login", next=request.path))
        if not user.get("is_superadmin"):
            flash("Доступ разрешён только главному администратору.", "error")
            return redirect(url_for("home"))
        return view(*args, **kwargs)

    return wrapped


def create_histogram(series, title, col_name: str = "", is_categorical: bool = False):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    fig.patch.set_facecolor("#0f1c38")
    ax.set_facecolor("#0b152c")

    if is_categorical:
        counts = series.dropna().astype(str).value_counts().sort_index()
        cat_map = {
            str(code): label
            for code, label, _ in FEATURE_META.get(col_name, {}).get("categories", [])
        }
        labels = [cat_map.get(k, f"Значение {k}") for k in counts.index]
        short_labels = [lbl if len(lbl) <= 22 else lbl[:20] + "…" for lbl in labels]
        bars = ax.bar(
            short_labels,
            counts.values,
            color="#38bdf8",
            edgecolor="#0f1c38",
            alpha=0.88,
            width=0.55,
        )
        ax.bar_label(bars, padding=3, color="#cbd5e1", fontsize=9)
        ax.set_xlabel(FEATURE_META.get(col_name, {}).get("name", col_name), color="#cbd5e1", fontsize=10)
        if len(short_labels) > 4:
            ax.tick_params(axis="x", rotation=18)
    else:
        ax.hist(series.dropna(), bins=25, color="#38bdf8", edgecolor="#0f1c38", alpha=0.88)
        ax.set_xlabel(FEATURE_META.get(col_name, {}).get("name", col_name or "Значение"), color="#cbd5e1", fontsize=10)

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


def _parse_model_id_arg() -> int | None:
    raw = request.values.get("model_id", "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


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
# Главная страница и личная история прогнозов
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
# Админ-панель и конструктор обучения моделей (для супер-админа)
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


@app.route("/admin/train", methods=["GET", "POST"])
@superadmin_required
def admin_train():
    selected_project = request.values.get("project_code", "GT")
    if selected_project not in PROJECTS:
        selected_project = "GT"

    task_type = PROJECTS[selected_project]["task_type"]
    default_scaler = DEFAULT_SCALER_BY_TASK[task_type]

    train_result = None
    form_state = {
        "project_code": selected_project,
        "scaler": request.form.get("scaler", default_scaler) if request.method == "POST" else default_scaler,
        "target_threshold": request.form.get("target_threshold", ""),
        "secondary_threshold": request.form.get("secondary_threshold", ""),
        "test_size": request.form.get("test_size", "0.2"),
        "random_state": request.form.get("random_state", "42"),
        "fit_intercept": True if request.method == "GET" else (request.form.get("fit_intercept") == "on"),
        "positive": False if request.method == "GET" else (request.form.get("positive") == "on"),
        "C": request.form.get("C", "1.0"),
        "max_iter": request.form.get("max_iter", "1000"),
        "class_weight": request.form.get("class_weight", "none"),
        "activate": True if request.method == "GET" else (request.form.get("activate") == "on"),
        "selected_features": request.form.getlist("features") or list(PROJECTS[selected_project]["features"]),
    }

    if request.method == "POST":
        def _parse_opt_float(val_str):
            s = (val_str or "").strip().replace(",", ".")
            if s == "":
                return None
            return float(s)

        try:
            target_thr = _parse_opt_float(form_state["target_threshold"])
            secondary_thr = _parse_opt_float(form_state["secondary_threshold"])
            test_size = float(form_state["test_size"].replace(",", "."))
            random_state = int(form_state["random_state"])
            c_val = float(form_state["C"].replace(",", "."))
            max_iter_val = int(form_state["max_iter"])
            cw_val = "balanced" if form_state["class_weight"] == "balanced" else None

            train_result = train_custom_model(
                project_code=selected_project,
                target_threshold=target_thr,
                secondary_threshold=secondary_thr,
                test_size=test_size,
                random_state=random_state,
                selected_features=form_state["selected_features"],
                activate=form_state["activate"],
                scaler=form_state["scaler"],
                fit_intercept=form_state["fit_intercept"],
                positive=form_state["positive"],
                C=c_val,
                max_iter=max_iter_val,
                class_weight=cw_val,
            )
            if train_result["met_goal"]:
                flash(
                    f"Модель «{train_result['iteration_code']}» успешно обучена и сохранена в БД!",
                    "success",
                )
            else:
                flash(
                    f"Модель «{train_result['iteration_code']}» обучена и сохранена в БД, но заданный порог качества не был достигнут.",
                    "warning",
                )
        except Exception as exc:
            flash(f"Ошибка при обучении модели: {exc}", "error")

    project_meta = {}
    for code, cfg in PROJECTS.items():
        t_type = cfg["task_type"]
        project_meta[code] = {
            "code": code,
            "title": cfg["title"],
            "target": cfg["target"],
            "target_name": cfg["target_name"],
            "task_type": t_type,
            "auto_algorithm": ALGORITHMS_BY_TASK[t_type][0][1],
            "default_scaler": DEFAULT_SCALER_BY_TASK[t_type],
            "features": [
                {"code": f, "name": FEATURE_META.get(f, {}).get("name", f)}
                for f in cfg["features"]
            ],
        }

    all_models = get_all_models_with_metrics()
    return render_template(
        "admin_train.html",
        project_meta=project_meta,
        scalers=list(SCALERS.items()),
        form_state=form_state,
        train_result=train_result,
        all_models=all_models,
    )


@app.route("/admin/model/<int:model_id>/activate", methods=["POST"])
@superadmin_required
def admin_activate_model(model_id):
    ok, msg = activate_model_by_id(model_id)
    flash(msg, "success" if ok else "error")
    return redirect(url_for("admin_train"))


# ============================================================================
# Разделы проектов и интерактивные тесты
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

    selected_model_id = _parse_model_id_arg()
    bundle = get_project_bundle(project_code, model_id=selected_model_id)
    config = bundle["config"]
    questions = get_test_questions(project_code, model_id=bundle["model_id"])
    iterations = get_model_iterations_for_task(project_code)

    form_values = {q["column"]: str(q["default"]) for q in questions}
    prediction_result = None
    auto_start = False

    if request.method == "POST":
        form_values = {q["column"]: request.form.get(q["column"], "") for q in questions}
        result, errors = predict_from_form(project_code, form_values, model_id=bundle["model_id"])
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
        model_meta=bundle["meta"],
        active_model_id=bundle["model_id"],
        active_iteration=bundle["iteration_code"],
        active_algorithm=bundle["algorithm_name"],
        iterations=iterations,
        auto_start=auto_start,
    )


@app.route("/<project_code>/<section>")
def project_section(project_code, section):
    if project_code not in PROJECTS or section not in SECTIONS:
        abort(404)

    selected_model_id = _parse_model_id_arg()
    bundle = get_project_bundle(project_code, model_id=selected_model_id)
    config = bundle["config"]
    data = bundle["data"]
    metrics = bundle["metrics"]
    target = config["target"]
    task_type = config["task_type"]
    iterations = get_model_iterations_for_task(project_code)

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
    chart_caption = ""
    chart_options = None
    iad_options = None

    if section == "iad":
        iad_cols = [(target, f"{FEATURE_META.get(target, {}).get('name', target)} ({target} — целевой)")] + [
            (col, f"{FEATURE_META.get(col, {}).get('name', col)} ({col})")
            for col in bundle["feature_columns"]
        ]
        selected_iad_col = request.args.get("feature", target)
        if selected_iad_col not in {c for c, _ in iad_cols}:
            selected_iad_col = target
        build_iad = request.args.get("build") == "1"
        if build_iad:
            is_cat = (selected_iad_col in CATEGORICAL_COLUMNS) or (selected_iad_col == target and task_type == "classification")
            chart = create_histogram(
                data[selected_iad_col],
                f"Распределение признака: {selected_iad_col}",
                col_name=selected_iad_col,
                is_categorical=is_cat,
            )
            chart_caption = FEATURE_META.get(selected_iad_col, {}).get("description", "")
        iad_options = {
            "columns": iad_cols,
            "selected_col": selected_iad_col,
            "built": build_iad,
        }

    top_weights = get_top_weights(bundle["model_id"], limit=12) if section in ("model", "interpretation", "charts") else []

    if section == "charts":
        avail_metrics = CHART_METRICS_CLASSIFICATION if task_type == "classification" else CHART_METRICS_REGRESSION
        avail_single = SINGLE_METRICS_CLF if task_type == "classification" else SINGLE_METRICS_REG
        selected_metric = request.args.get("metric", "metrics_overview")
        if selected_metric not in {k for k, _ in avail_metrics}:
            selected_metric = "metrics_overview"

        selected_single = request.args.get("single_metric", avail_single[0][0])
        if selected_single not in {k for k, _ in avail_single}:
            selected_single = avail_single[0][0]

        default_type = "heatmap" if (selected_metric == "actual_vs_pred" and task_type == "classification") else (
            "scatter" if selected_metric == "actual_vs_pred" else (
                "hist" if (selected_metric == "errors_dist" and task_type == "regression") else (
                    "barh" if selected_metric == "feature_weights" else "bar"
                )
            )
        )
        selected_type = request.args.get("chart_type", default_type)
        if selected_type not in {k for k, _ in CHART_TYPES}:
            selected_type = "bar"

        build_chart = request.args.get("build") == "1"
        if build_chart:
            chart, chart_caption = render_custom_chart(
                bundle=bundle,
                top_weights=top_weights,
                iterations=iterations,
                chart_metric=selected_metric,
                chart_type=selected_type,
                single_metric=selected_single,
            )

        chart_options = {
            "avail_metrics": avail_metrics,
            "avail_types": CHART_TYPES,
            "avail_single": avail_single,
            "selected_metric": selected_metric,
            "selected_type": selected_type,
            "selected_single": selected_single,
            "iterations_count": len(iterations),
            "built": build_chart,
        }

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
        model_meta=bundle["meta"],
        features=features,
        chart=chart,
        chart_caption=chart_caption,
        chart_options=chart_options,
        iad_options=iad_options,
        top_weights=top_weights,
        target_mean=metrics["target_mean"],
        target_median=metrics["target_median"],
        task_type=task_type,
        active_model_id=bundle["model_id"],
        active_algorithm=bundle.get("algorithm_name", ""),
        active_iteration=bundle.get("iteration_code", ""),
        iterations=iterations,
    )


if __name__ == "__main__":
    ensure_initialized()
    app.run(debug=True)
