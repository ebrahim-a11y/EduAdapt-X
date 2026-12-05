"""Adaptive practice session blueprint integrating Phase 6 recommendation engine."""

from __future__ import annotations

import uuid

from flask import Blueprint, current_app, flash, redirect, render_template, request, session, url_for
from flask_login import current_user

from app.blueprints.auth import role_required
from src.recommender import DuplicateAttemptError

practice_bp = Blueprint("practice", __name__, url_prefix="/practice")


@practice_bp.route("/", methods=["GET"])
@role_required("student")
def start_practice():
    """Present the next personalized question without exposing its answer."""
    services = current_app.extensions["eduadapt_services"]
    recommender = services.get_recommender()

    skill_filter = request.args.get("skill_id", "").strip() or None
    rec = recommender.recommend_next(
        student_id=current_user.student_key,
        skill_filter=skill_filter,
        record_history=True,
    )

    skills = [
        {"skill_id": sid, "skill_name": services.question_bank.get_skill_name(sid)}
        for sid in services.question_bank.list_skill_ids()
    ]

    if rec.get("no_recommendation") or rec.get("question") is None:
        session.pop("pending_attempt", None)
        return render_template(
            "practice/question.html",
            recommendation=rec,
            attempt_id=None,
            skills=skills,
            selected_skill_id=skill_filter or "",
        )

    attempt_id = f"att-{uuid.uuid4().hex}"
    session["pending_attempt"] = {
        "attempt_id": attempt_id,
        "question_id": rec["question"]["question_id"],
        "student_key": current_user.student_key,
    }

    return render_template(
        "practice/question.html",
        recommendation=rec,
        attempt_id=attempt_id,
        skills=skills,
        selected_skill_id=skill_filter or "",
    )


@practice_bp.route("/submit", methods=["POST"])
@role_required("student")
def submit_answer():
    """Validate, grade, persist attempt via Phase 6 engine, and display feedback."""
    services = current_app.extensions["eduadapt_services"]
    recommender = services.get_recommender()

    submitted_attempt_id = request.form.get("attempt_id", "").strip()
    submitted_question_id = request.form.get("question_id", "").strip()
    submitted_answer = request.form.get("answer", "").strip()

    pending = session.get("pending_attempt")
    if not pending:
        flash("This practice question has already been submitted or expired.", "warning")
        return redirect(url_for("practice.start_practice"))

    if (
        pending.get("attempt_id") != submitted_attempt_id
        or pending.get("question_id") != submitted_question_id
        or pending.get("student_key") != current_user.student_key
    ):
        return (
            render_template(
                "errors/400.html",
                message="Invalid or tampered practice submission rejected.",
            ),
            400,
        )

    if not submitted_answer:
        flash("Please select or enter an answer before submitting.", "warning")
        return redirect(url_for("practice.start_practice"))

    try:
        result = recommender.submit_attempt(
            student_id=current_user.student_key,
            attempt_id=submitted_attempt_id,
            question_id=submitted_question_id,
            submitted_answer=submitted_answer,
            record_next_recommendation=False,
        )
    except DuplicateAttemptError:
        session.pop("pending_attempt", None)
        flash("Duplicate submission prevented. Moving to your next question.", "warning")
        return redirect(url_for("practice.start_practice"))
    except (KeyError, ValueError) as exc:
        flash(f"Could not process submission: {exc}", "danger")
        return redirect(url_for("practice.start_practice"))

    # Clear pending attempt immediately after successful grading & persistence
    session.pop("pending_attempt", None)

    question_obj = services.question_bank.get_question(submitted_question_id)
    updated_analytics = services.get_student_analytics(current_user.student_key)

    return render_template(
        "practice/feedback.html",
        question=question_obj,
        result=result,
        analytics=updated_analytics,
    )
