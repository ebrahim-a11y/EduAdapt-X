"""Phase 8 End-to-End Integration, Application Reinitialization Persistence, Model Failure Handling, and Leakage Tests."""

from __future__ import annotations

from pathlib import Path
import re
import pytest

from app import create_app
from app.models import User
from app.services import EduAdaptServices
from src.config import Settings
from src.inference.predict import load_dkt_artifacts, load_sakt_artifacts, predict_next_correctness_sakt
from src.models.baseline import load_baseline_model


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert match is not None
    return match.group(1)


def _login(client, username: str, password: str):
    page = client.get("/login")
    token = _extract_csrf(page.get_data(as_text=True))
    return client.post(
        "/login",
        data={"csrf_token": token, "username": username, "password": password},
        follow_redirects=True,
    )


def test_database_persistence_across_app_reinitialization(tmp_path):
    """Phase 8 persistence test across Flask app/service reinitialization in the same Python process."""
    users_db = tmp_path / "persist_users.db"
    practice_db = tmp_path / "persist_practice.db"
    model, meta = load_dkt_artifacts()

    # --- App Instance 1 ---
    services1 = EduAdaptServices(
        practice_db_path=practice_db, dkt_model=model, metadata=meta
    )
    app1 = create_app(
        test_config={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{users_db}",
            "SECRET_KEY": "persist-test-key",
        },
        services=services1,
    )
    client1 = app1.test_client()

    # Register student (attempting role escalation via extra form field 'role=teacher')
    reg_html = client1.get("/register").get_data(as_text=True)
    reg_resp = client1.post(
        "/register",
        data={
            "csrf_token": _extract_csrf(reg_html),
            "full_name": "Persist Student",
            "username": "stu_persist",
            "email": "persist@edu.test",
            "password": "PersistPass123!",
            "confirm_password": "PersistPass123!",
            "role": "teacher",  # escalation attempt must be ignored
        },
        follow_redirects=True,
    )
    assert reg_resp.status_code == 200
    with app1.app_context():
        stu = User.query.filter_by(username="stu_persist").first()
        assert stu is not None and stu.role == "student"
        stu_id = stu.id
        stu_key = stu.student_key

    # Create teacher & assign student via CLI
    runner = app1.test_cli_runner()
    assert runner.invoke(
        args=["create-teacher", "--username", "prof_p", "--email", "p@edu.test", "--name", "Prof P"],
        input="TeacherPass123!\nTeacherPass123!\n",
    ).exit_code == 0
    assert runner.invoke(
        args=["assign-student", "--teacher", "prof_p", "--student", "stu_persist"]
    ).exit_code == 0

    # Log in as student, submit 1 correct and 1 incorrect answer
    _login(client1, "stu_persist", "PersistPass123!")
    p1 = client1.get("/practice/").get_data(as_text=True)
    q1 = re.search(r'name="question_id"\s+value="([^"]+)"', p1).group(1)
    a1 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p1).group(1)
    q1_ans = services1.question_bank.get_question(q1).correct_answer
    client1.post(
        "/practice/submit",
        data={"csrf_token": _extract_csrf(p1), "attempt_id": a1, "question_id": q1, "answer": q1_ans},
    )

    p2 = client1.get("/practice/").get_data(as_text=True)
    q2 = re.search(r'name="question_id"\s+value="([^"]+)"', p2).group(1)
    a2 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p2).group(1)
    client1.post(
        "/practice/submit",
        data={"csrf_token": _extract_csrf(p2), "attempt_id": a2, "question_id": q2, "answer": "WRONG"},
    )
    assert len(services1.store.get_student_attempts(stu_key)) == 2
    assert len(services1.store.get_recent_recommendations(stu_key, limit=10)) == 2

    # --- Simulate Flask App & Service Reinitialization (Same Python Process, Same SQLite DBs) ---
    del client1, app1, services1

    services2 = EduAdaptServices(
        practice_db_path=practice_db, dkt_model=model, metadata=meta
    )
    app2 = create_app(
        test_config={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{users_db}",
            "SECRET_KEY": "persist-test-key",
        },
        services=services2,
    )
    client2 = app2.test_client()

    # Log in again as student -> verify persisted attempts, 50.0% accuracy, and recommendation history
    _login(client2, "stu_persist", "PersistPass123!")
    dash_html = client2.get("/student/dashboard").get_data(as_text=True)
    assert "50.0%" in dash_html
    assert q1 in dash_html and q2 in dash_html
    assert len(services2.store.get_student_attempts(stu_key)) == 2
    assert len(services2.store.get_recent_recommendations(stu_key, limit=10)) == 2

    # Log out and log in as teacher -> verify assigned student progress persisted
    client2.post("/logout", data={"csrf_token": _extract_csrf(dash_html)})
    _login(client2, "prof_p", "TeacherPass123!")
    detail = client2.get(f"/teacher/student/{stu_id}")
    assert detail.status_code == 200
    assert "Persist Student" in detail.get_data(as_text=True)
    assert "50.0%" in detail.get_data(as_text=True)


def test_model_failure_handling_graceful_degradation(tmp_path, monkeypatch):
    """Mandatory Phase 8 test: missing model artifact or inference exception never fabricates predictions."""
    import app.services as app_services_mod

    monkeypatch.setattr(
        app_services_mod,
        "load_dkt_artifacts",
        lambda *a, **kw: (_ for _ in ()).throw(FileNotFoundError("Simulated missing dkt_lstm.keras")),
    )

    services = EduAdaptServices(
        practice_db_path=tmp_path / "fail_practice.db",
        temperature_path=tmp_path / "missing_temp.json",
    )
    app = create_app(
        test_config={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'fail_users.db'}",
            "SECRET_KEY": "fail-test-key",
        },
        services=services,
    )
    client = app.test_client()

    reg_html = client.get("/register").get_data(as_text=True)
    client.post(
        "/register",
        data={
            "csrf_token": _extract_csrf(reg_html),
            "full_name": "Fallback Student",
            "username": "stu_fb",
            "email": "fb@edu.test",
            "password": "FallbackPass123!",
            "confirm_password": "FallbackPass123!",
        },
        follow_redirects=True,
    )
    _login(client, "stu_fb", "FallbackPass123!")

    # Practice still works via Beta-Binomial mastery when DKT-LSTM is unavailable
    p1 = client.get("/practice/")
    assert p1.status_code == 200
    p1_html = p1.get_data(as_text=True)
    q1 = re.search(r'name="question_id"\s+value="([^"]+)"', p1_html).group(1)
    a1 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p1_html).group(1)
    q1_ans = services.question_bank.get_question(q1).correct_answer

    sub = client.post(
        "/practice/submit",
        data={"csrf_token": _extract_csrf(p1_html), "attempt_id": a1, "question_id": q1, "answer": q1_ans},
        follow_redirects=True,
    )
    assert sub.status_code == 200
    assert "Correct!" in sub.get_data(as_text=True)

    # Next practice clearly states DKT-LSTM is unavailable (never fabricates prediction)
    p2_html = client.get("/practice/").get_data(as_text=True)
    assert "DKT-LSTM prediction is currently unavailable" in p2_html

    # Insights page gracefully displays unavailable banner instead of 500 error
    ins = client.get("/student/insights")
    assert ins.status_code == 200
    assert "DKT-LSTM Unavailable" in ins.get_data(as_text=True)


def test_models_available_and_no_forbidden_dataset_references():
    """Verify DKT-LSTM, SAKT, and Logistic Regression artifacts load and no live code touches test split."""
    baseline = load_baseline_model(Settings.SAVED_MODELS_DIR / "baseline_logreg.joblib")
    assert baseline is not None

    dkt_model, meta = load_dkt_artifacts()
    assert dkt_model is not None and meta["num_skills_vocab"] == 149

    sakt_model, _ = load_sakt_artifacts()
    sakt_pred = predict_next_correctness_sakt([("165", 1)], "165", model=sakt_model, metadata=meta)
    assert 0.0 <= sakt_pred["predicted_probability"] <= 1.0

    # Audit live web & recommender directories for any test-dataset references
    forbidden = ("sequences_test.npz", "test_interactions.csv", "skill_builder_data_corrected_collapsed.csv")
    for folder in (Settings.BASE_DIR / "app", Settings.BASE_DIR / "src" / "recommender"):
        for py_file in folder.rglob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                assert token not in text, f"Forbidden research dataset reference '{token}' in {py_file}"


def test_inference_and_explainability_runtime_failures(tmp_path, monkeypatch):
    """Verify graceful degradation when DKT-LSTM loads but prediction or IG fails at runtime."""
    import src.inference.predict as predict_mod
    import src.recommender.engine as engine_mod

    model, meta = load_dkt_artifacts()
    services = EduAdaptServices(
        practice_db_path=tmp_path / "rt_fail_practice.db",
        dkt_model=model,
        metadata=meta,
    )
    app = create_app(
        test_config={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'rt_fail_users.db'}",
            "SECRET_KEY": "rt-fail-key",
        },
        services=services,
    )
    client = app.test_client()

    reg_html = client.get("/register").get_data(as_text=True)
    client.post(
        "/register",
        data={
            "csrf_token": _extract_csrf(reg_html),
            "full_name": "Runtime Fail Student",
            "username": "stu_rtfail",
            "email": "rtfail@edu.test",
            "password": "RuntimePass123!",
            "confirm_password": "RuntimePass123!",
        },
        follow_redirects=True,
    )
    _login(client, "stu_rtfail", "RuntimePass123!")

    # Seed 1 real attempt so student is no longer in cold start
    p1 = client.get("/practice/").get_data(as_text=True)
    q1 = re.search(r'name="question_id"\s+value="([^"]+)"', p1).group(1)
    a1 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p1).group(1)
    q1_ans = services.question_bank.get_question(q1).correct_answer
    client.post(
        "/practice/submit",
        data={"csrf_token": _extract_csrf(p1), "attempt_id": a1, "question_id": q1, "answer": q1_ans},
        follow_redirects=True,
    )

    # 1. Simulate DKT-LSTM prediction exception after model is loaded
    monkeypatch.setattr(
        engine_mod,
        "predict_next_correctness",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated DKT predict crash")),
    )

    with app.app_context():
        stu = User.query.filter_by(username="stu_rtfail").first()
        stu_key = stu.student_key

    # Direct public interface assertions: model_unavailable=True and no fabricated probabilities
    fallback_rec = services.get_recommender().recommend_next(stu_key, record_history=False)
    assert fallback_rec["prediction"]["model_unavailable"] is True
    assert fallback_rec["prediction"]["raw_probability"] is None
    assert fallback_rec["prediction"]["calibrated_probability"] is None
    assert fallback_rec["prediction"]["effective_probability"] is None

    p2 = client.get("/practice/")
    assert p2.status_code == 200
    p2_html = p2.get_data(as_text=True)
    assert "DKT-LSTM prediction is currently unavailable" in p2_html
    assert "Simulated DKT predict crash" not in p2_html  # No internal exception leaked

    # Submit another practice answer while DKT prediction fails -> grading, history & mastery still update
    q2 = re.search(r'name="question_id"\s+value="([^"]+)"', p2_html).group(1)
    a2 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p2_html).group(1)
    q2_obj = services.question_bank.get_question(q2)
    sub2 = client.post(
        "/practice/submit",
        data={
            "csrf_token": _extract_csrf(p2_html),
            "attempt_id": a2,
            "question_id": q2,
            "answer": q2_obj.correct_answer,
        },
        follow_redirects=True,
    )
    assert sub2.status_code == 200
    assert "Correct!" in sub2.get_data(as_text=True)
    assert len(services.store.get_student_attempts(stu_key)) == 2
    analytics_after = services.get_student_analytics(stu_key)
    assert analytics_after["total_attempts"] == 2
    assert analytics_after["correct_count"] == 2

    # 2. Simulate Integrated Gradients failure during /student/insights
    monkeypatch.setattr(
        predict_mod,
        "compute_integrated_gradients",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Simulated IG failure")),
    )
    ins_data = services.get_prediction_insights(stu_key, q2_obj.skill_id, n_mc_passes=3, ig_steps=5)
    assert ins_data["model_unavailable"] is True
    assert "uncertainty" not in ins_data
    assert "explanation" not in ins_data

    ins = client.get("/student/insights")
    assert ins.status_code == 200
    ins_html = ins.get_data(as_text=True)
    assert "DKT-LSTM Unavailable" in ins_html
    assert "Simulated IG failure" not in ins_html  # No traceback or internal error leaked
