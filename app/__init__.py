"""EduAdapt-X Flask application factory."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import secrets
from typing import Any

import click
from dotenv import load_dotenv
from flask import Flask, render_template

from app.blueprints.auth import auth_bp
from app.blueprints.practice import practice_bp
from app.blueprints.student import student_bp
from app.blueprints.teacher import teacher_bp
from app.extensions import csrf, db, login_manager
from app.models import TeacherStudentAssignment, User
from app.services import EduAdaptServices
from src.config import Settings


def create_app(
    test_config: dict[str, Any] | None = None,
    services: EduAdaptServices | None = None,
) -> Flask:
    """Create and configure the modular EduAdapt-X Flask application."""
    load_dotenv(Settings.BASE_DIR / ".env")

    app = Flask(
        __name__,
        instance_path=str(Settings.BASE_DIR / "instance"),
        template_folder="templates",
        static_folder="static",
    )
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)

    env_secret = os.getenv("SECRET_KEY", "").strip()
    is_testing = bool(test_config and test_config.get("TESTING"))
    is_dev = os.getenv("FLASK_ENV", "development").lower() == "development"
    if not env_secret or env_secret == "change-this-to-a-random-secret-key":
        if is_testing or is_dev:
            env_secret = secrets.token_hex(32)
        else:
            raise RuntimeError("SECRET_KEY environment variable must be set in production.")

    default_db_uri = f"sqlite:///{Path(app.instance_path) / 'eduadapt_users.db'}"
    app.config.from_mapping(
        SECRET_KEY=env_secret,
        SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", default_db_uri),
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=4),
        WTF_CSRF_ENABLED=True,
    )

    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)

    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id: str) -> User | None:
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return None
        return db.session.get(User, uid)

    if services is None:
        practice_db = app.config.get("PRACTICE_DB_PATH")
        services = EduAdaptServices(
            practice_db_path=Path(practice_db) if practice_db else None
        )
    app.extensions["eduadapt_services"] = services

    app.register_blueprint(auth_bp)
    app.register_blueprint(student_bp)
    app.register_blueprint(practice_bp)
    app.register_blueprint(teacher_bp)

    @app.errorhandler(400)
    def bad_request(_err):
        return render_template("errors/400.html"), 400

    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(_err):
        return render_template("errors/500.html"), 500

    with app.app_context():
        db.create_all()

    _register_cli(app)
    return app


def _register_cli(app: Flask) -> None:
    @app.cli.command("create-teacher")
    @click.option("--username", required=True)
    @click.option("--email", required=True)
    @click.option("--name", required=True)
    @click.option("--password", prompt=True, hide_input=True, confirmation_prompt=True)
    def create_teacher(username: str, email: str, name: str, password: str) -> None:
        """Securely create a teacher account via CLI (no hardcoded default password)."""
        if User.query.filter((User.username == username) | (User.email == email.lower())).first():
            raise click.ClickException("Username or email already exists.")
        teacher = User(
            username=username.strip(),
            email=email.strip().lower(),
            full_name=name.strip(),
            role="teacher",
        )
        teacher.set_password(password)
        db.session.add(teacher)
        db.session.commit()
        click.echo(f"Created teacher account '{teacher.username}' (id={teacher.id}).")

    @app.cli.command("assign-student")
    @click.option("--teacher", "teacher_username", required=True)
    @click.option("--student", "student_username", required=True)
    def assign_student(teacher_username: str, student_username: str) -> None:
        """Authorize a teacher to monitor a specific student."""
        teacher = User.query.filter_by(username=teacher_username, role="teacher").first()
        student = User.query.filter_by(username=student_username, role="student").first()
        if not teacher or not student:
            raise click.ClickException("Teacher or student account not found.")
        exists = TeacherStudentAssignment.query.filter_by(
            teacher_id=teacher.id, student_id=student.id
        ).first()
        if exists:
            click.echo("Assignment already exists.")
            return
        db.session.add(
            TeacherStudentAssignment(teacher_id=teacher.id, student_id=student.id)
        )
        db.session.commit()
        click.echo(f"Assigned student '{student.username}' to teacher '{teacher.username}'.")
