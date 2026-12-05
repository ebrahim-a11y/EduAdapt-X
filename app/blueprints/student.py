"""Student dashboard and AI learning insights blueprint."""

from __future__ import annotations

from flask import Blueprint, current_app, render_template, request
from flask_login import current_user

from app.blueprints.auth import role_required

student_bp = Blueprint("student", __name__, url_prefix="/student")


@student_bp.route("/dashboard")
@role_required("student")
def dashboard():
    services = current_app.extensions["eduadapt_services"]
    analytics = services.get_student_analytics(current_user.student_key)
    skills = [
        {"skill_id": sid, "skill_name": services.question_bank.get_skill_name(sid)}
        for sid in services.question_bank.list_skill_ids()
    ]
    return render_template(
        "student/dashboard.html",
        analytics=analytics,
        skills=skills,
    )


@student_bp.route("/insights")
@role_required("student")
def insights():
    """Display DKT-LSTM prediction, Phase 5 uncertainty, and Integrated Gradients explanation."""
    services = current_app.extensions["eduadapt_services"]
    analytics = services.get_student_analytics(current_user.student_key)
    available_ids = services.question_bank.list_skill_ids()

    requested_skill = request.args.get("skill_id", "").strip()
    if requested_skill and requested_skill in available_ids:
        target_skill_id = requested_skill
    elif analytics["skills_ranked"]:
        target_skill_id = analytics["skills_ranked"][0]["skill_id"]
    else:
        target_skill_id = available_ids[0]

    prediction_insights = services.get_prediction_insights(
        student_key=current_user.student_key,
        target_skill_id=target_skill_id,
        n_mc_passes=15,
        ig_steps=30,
    )
    skills = [
        {"skill_id": sid, "skill_name": services.question_bank.get_skill_name(sid)}
        for sid in available_ids
    ]
    return render_template(
        "student/insights.html",
        analytics=analytics,
        insights=prediction_insights,
        selected_skill_id=target_skill_id,
        skills=skills,
    )
