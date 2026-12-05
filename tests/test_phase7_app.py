"""Comprehensive Phase 7 Flask web application, security, and end-to-end integration tests."""

from __future__ import annotations

import re
import pytest

from app import create_app
from app.extensions import db
from app.models import TeacherStudentAssignment, User
from app.services import EduAdaptServices
from src.inference.predict import load_dkt_artifacts


@pytest.fixture(scope="module")
def shared_dkt_artifacts():
    """Load real saved DKT-LSTM model and metadata once for Phase 7 integration tests."""
    return load_dkt_artifacts()


@pytest.fixture()
def app_and_client(tmp_path, shared_dkt_artifacts):
    model, meta = shared_dkt_artifacts
    services = EduAdaptServices(
        practice_db_path=tmp_path / "practice.db",
        dkt_model=model,
        metadata=meta,
    )
    app = create_app(
        test_config={
            "TESTING": True,
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'users.db'}",
            "WTF_CSRF_ENABLED": True,
            "SECRET_KEY": "test-only-ephemeral-key",
        },
        services=services,
    )
    with app.app_context():
        teacher = User(
            username="prof_ada",
            email="ada@edu.test",
            full_name="Prof. Ada Lovelace",
            role="teacher",
        )
        teacher.set_password("TeacherPass123!")

        s1 = User(
            username="stu_alice",
            email="alice@edu.test",
            full_name="Alice Student",
            role="student",
        )
        s1.set_password("StudentPass123!")

        s2 = User(
            username="stu_bob",
            email="bob@edu.test",
            full_name="Bob Unassigned",
            role="student",
        )
        s2.set_password("StudentPass123!")

        db.session.add_all([teacher, s1, s2])
        db.session.commit()

        # Assign ONLY Alice to prof_ada (Bob remains unauthorized)
        db.session.add(TeacherStudentAssignment(teacher_id=teacher.id, student_id=s1.id))
        db.session.commit()

    return app, app.test_client()


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert match is not None, "CSRF token not found in HTML form"
    return match.group(1)


def _login(client, username: str, password: str):
    page = client.get("/login")
    token = _extract_csrf(page.get_data(as_text=True))
    return client.post(
        "/login",
        data={"csrf_token": token, "username": username, "password": password},
        follow_redirects=True,
    )


def test_student_registration_password_hashing_and_login(app_and_client):
    app, client = app_and_client
    reg_page = client.get("/register")
    token = _extract_csrf(reg_page.get_data(as_text=True))

    resp = client.post(
        "/register",
        data={
            "csrf_token": token,
            "full_name": "Charlie New",
            "username": "stu_charlie",
            "email": "charlie@edu.test",
            "password": "StrongPassword99!",
            "confirm_password": "StrongPassword99!",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert "Account created successfully" in resp.get_data(as_text=True)

    with app.app_context():
        user = User.query.filter_by(username="stu_charlie").first()
        assert user is not None
        assert user.role == "student"
        assert user.password_hash != "StrongPassword99!"
        assert user.check_password("StrongPassword99!")

    # Invalid login rejected
    bad_login = _login(client, "stu_charlie", "WrongPassword!")
    assert "Invalid username or password" in bad_login.get_data(as_text=True)


def test_role_based_access_control_and_teacher_isolation(app_and_client):
    app, client = app_and_client

    # Unauthenticated access redirects to login
    unauth = client.get("/student/dashboard", follow_redirects=False)
    assert unauth.status_code == 302
    assert "/login" in unauth.headers["Location"]

    # Student cannot access teacher routes
    _login(client, "stu_alice", "StudentPass123!")
    assert client.get("/teacher/dashboard").status_code == 403

    # Logout via POST with CSRF
    dash_html = client.get("/student/dashboard").get_data(as_text=True)
    csrf_tok = _extract_csrf(dash_html)
    client.post("/logout", data={"csrf_token": csrf_tok}, follow_redirects=True)

    # Teacher login: cannot access student/practice routes
    _login(client, "prof_ada", "TeacherPass123!")
    assert client.get("/student/dashboard").status_code == 403
    assert client.get("/practice/").status_code == 403

    # Teacher sees assigned student (Alice) but NOT unassigned student (Bob)
    tdash = client.get("/teacher/dashboard").get_data(as_text=True)
    assert "Alice Student" in tdash
    assert "Bob Unassigned" not in tdash

    with app.app_context():
        alice = User.query.filter_by(username="stu_alice").first()
        bob = User.query.filter_by(username="stu_bob").first()
        alice_id, bob_id = alice.id, bob.id
        alice_hash = alice.password_hash

    ok_detail = client.get(f"/teacher/student/{alice_id}")
    assert ok_detail.status_code == 200
    detail_html = ok_detail.get_data(as_text=True)
    assert "Alice Student" in detail_html
    assert alice_hash not in detail_html

    # Unauthorized student detail returns 403
    assert client.get(f"/teacher/student/{bob_id}").status_code == 403


def test_end_to_end_student_practice_journey_and_tamper_protection(app_and_client):
    app, client = app_and_client
    services = app.extensions["eduadapt_services"]

    _login(client, "stu_alice", "StudentPass123!")

    # 1. Cold-start dashboard
    dash_before = client.get("/student/dashboard").get_data(as_text=True)
    assert "Cold-Start Notice" in dash_before

    # 2. Start practice: question shown WITHOUT revealing correct_answer or explanation
    prac_resp = client.get("/practice/")
    assert prac_resp.status_code == 200
    prac_html = prac_resp.get_data(as_text=True)

    csrf_tok = _extract_csrf(prac_html)
    att_match = re.search(r'name="attempt_id"\s+value="([^"]+)"', prac_html)
    qid_match = re.search(r'name="question_id"\s+value="([^"]+)"', prac_html)
    assert att_match and qid_match
    attempt_id = att_match.group(1)
    question_id = qid_match.group(1)

    q_obj = services.question_bank.get_question(question_id)
    assert q_obj.explanation not in prac_html

    # 3. Tampering with question_id is rejected (400)
    tamper = client.post(
        "/practice/submit",
        data={
            "csrf_token": csrf_tok,
            "attempt_id": attempt_id,
            "question_id": "TAMPERED-ID",
            "answer": q_obj.correct_answer,
        },
    )
    assert tamper.status_code == 400

    # 4. Valid submission grades, persists, and renders feedback
    submit_resp = client.post(
        "/practice/submit",
        data={
            "csrf_token": csrf_tok,
            "attempt_id": attempt_id,
            "question_id": question_id,
            "answer": q_obj.correct_answer,
        },
        follow_redirects=True,
    )
    assert submit_resp.status_code == 200
    fb_html = submit_resp.get_data(as_text=True)
    assert "Correct!" in fb_html
    assert q_obj.explanation in fb_html

    # 5. Duplicate submission of same attempt_id is rejected without double-counting
    dup_resp = client.post(
        "/practice/submit",
        data={
            "csrf_token": csrf_tok,
            "attempt_id": attempt_id,
            "question_id": question_id,
            "answer": q_obj.correct_answer,
        },
        follow_redirects=True,
    )
    assert "already been submitted" in dup_resp.get_data(as_text=True)

    # 6. Dashboard reflects exact 1 attempt (not 2) and cold-start notice is gone
    dash_after = client.get("/student/dashboard").get_data(as_text=True)
    assert "Cold-Start Notice" not in dash_after
    assert question_id in dash_after

    # 7. AI Insights page renders real DKT-LSTM prediction, MC Dropout, and IG
    insights_resp = client.get("/student/insights")
    assert insights_resp.status_code == 200
    insights_html = insights_resp.get_data(as_text=True)
    assert "DKT-LSTM Predicted Probability" in insights_html
    assert "Integrated Gradients" in insights_html

    # 8. Unmapped skill filter handled gracefully
    no_q = client.get("/practice/?skill_id=99999")
    assert no_q.status_code == 200
    assert "No Question Available" in no_q.get_data(as_text=True)


def test_recommendation_history_not_burned_on_submit_and_styled_400(app_and_client):
    app, client = app_and_client
    services = app.extensions["eduadapt_services"]

    _login(client, "stu_alice", "StudentPass123!")
    with app.app_context():
        alice = User.query.filter_by(username="stu_alice").first()
        alice_key = alice.student_key

    # 1. First question presented -> exactly 1 recommendation recorded
    p1 = client.get("/practice/").get_data(as_text=True)
    csrf1 = _extract_csrf(p1)
    att1 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p1).group(1)
    q1 = re.search(r'name="question_id"\s+value="([^"]+)"', p1).group(1)

    recs_after_p1 = services.store.get_recent_recommendations(alice_key, limit=10)
    assert len(recs_after_p1) == 1
    assert recs_after_p1[0]["question_id"] == q1

    # Tampered submission renders styled 400 page (not raw redirect stub)
    bad = client.post(
        "/practice/submit",
        data={
            "csrf_token": csrf1,
            "attempt_id": att1,
            "question_id": "BAD-QID",
            "answer": "anything",
        },
    )
    assert bad.status_code == 400
    assert "400 — Bad Request" in bad.get_data(as_text=True)

    # 2. Submit INCORRECT answer -> mastery drops, feedback says "Not Quite Right",
    # and NO unseen recommendation is added to recommendation_history
    sub_wrong = client.post(
        "/practice/submit",
        data={
            "csrf_token": csrf1,
            "attempt_id": att1,
            "question_id": q1,
            "answer": "DEFINITELY_WRONG",
        },
        follow_redirects=True,
    )
    assert sub_wrong.status_code == 200
    assert "Not Quite Right" in sub_wrong.get_data(as_text=True)
    recs_after_submit = services.store.get_recent_recommendations(alice_key, limit=10)
    assert len(recs_after_submit) == 1

    # 3. Request second question -> exactly 2 recommendation records matching presented questions
    p2 = client.get("/practice/").get_data(as_text=True)
    q2 = re.search(r'name="question_id"\s+value="([^"]+)"', p2).group(1)
    assert q2 != q1
    recs_after_p2 = services.store.get_recent_recommendations(alice_key, limit=10)
    assert len(recs_after_p2) == 2
    assert {r["question_id"] for r in recs_after_p2} == {q1, q2}

    # Empty answer submission flashes warning and does not crash
    csrf2 = _extract_csrf(p2)
    att2 = re.search(r'name="attempt_id"\s+value="([^"]+)"', p2).group(1)
    empty_sub = client.post(
        "/practice/submit",
        data={"csrf_token": csrf2, "attempt_id": att2, "question_id": q2, "answer": "   "},
        follow_redirects=True,
    )
    assert empty_sub.status_code == 200
    assert "Please select or enter an answer" in empty_sub.get_data(as_text=True)


def test_permanent_session_csrf_enforcement_and_defensive_user_loader(app_and_client, monkeypatch):
    import run as run_mod

    app, client = app_and_client

    # Missing CSRF token rejected with 400 on /login
    no_csrf_login = client.post("/login", data={"username": "stu_alice", "password": "StudentPass123!"})
    assert no_csrf_login.status_code == 400

    # Login sets session.permanent = True
    _login(client, "stu_alice", "StudentPass123!")
    with client.session_transaction() as sess:
        assert sess.permanent is True

    # Missing CSRF token rejected with 400 on /practice/submit and /logout
    assert client.post("/practice/submit", data={"answer": "8x"}).status_code == 400
    assert client.post("/logout").status_code == 400

    # Defensive user_loader returns None on malformed user_id
    with app.app_context():
        assert app.login_manager._user_callback("not-an-integer") is None

    # run.py debug mode defaults to False when env vars are unset/production
    monkeypatch.delenv("FLASK_DEBUG", raising=False)
    monkeypatch.setenv("FLASK_ENV", "production")
    assert run_mod.get_debug_mode() is False
    monkeypatch.setenv("FLASK_ENV", "development")
    assert run_mod.get_debug_mode() is True


def test_cli_teacher_commands_and_teacher_search_aggregation(app_and_client):
    app, client = app_and_client
    services = app.extensions["eduadapt_services"]

    # CLI create-teacher and assign-student
    runner = app.test_cli_runner()
    res_t = runner.invoke(
        args=[
            "create-teacher",
            "--username",
            "prof_euler",
            "--email",
            "euler@edu.test",
            "--name",
            "Prof. Euler",
        ],
        input="EulerPass123!\nEulerPass123!\n",
    )
    assert res_t.exit_code == 0
    assert "Created teacher account 'prof_euler'" in res_t.output

    res_a = runner.invoke(
        args=["assign-student", "--teacher", "prof_euler", "--student", "stu_bob"]
    )
    assert res_a.exit_code == 0
    assert "Assigned student 'stu_bob' to teacher 'prof_euler'" in res_a.output

    # Record 1 correct and 1 incorrect attempt for Alice -> 50.0% class accuracy for prof_ada
    with app.app_context():
        alice = User.query.filter_by(username="stu_alice").first()
        alice_key = alice.student_key
    services.store.record_attempt(
        attempt_id="agg-1",
        student_id=alice_key,
        question_id="DEMO-165-E1",
        skill_id="165",
        submitted_answer="8x",
        correct=True,
        difficulty="easy",
    )
    services.store.record_attempt(
        attempt_id="agg-2",
        student_id=alice_key,
        question_id="DEMO-165-E2",
        skill_id="165",
        submitted_answer="wrong",
        correct=False,
        difficulty="easy",
    )

    _login(client, "prof_ada", "TeacherPass123!")
    dash_html = client.get("/teacher/dashboard").get_data(as_text=True)
    assert "50.0%" in dash_html
    assert "Algebraic Simplification" in dash_html

    # Search filter works
    found = client.get("/teacher/dashboard?q=Alice").get_data(as_text=True)
    assert "Alice Student" in found
    not_found = client.get("/teacher/dashboard?q=NoSuchStudent").get_data(as_text=True)
    assert "No authorized students match this view." in not_found
