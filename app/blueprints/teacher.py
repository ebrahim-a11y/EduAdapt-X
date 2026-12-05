"""Teacher dashboard and authorized student analytics blueprint."""

from __future__ import annotations

from flask import Blueprint, abort, current_app, render_template, request
from flask_login import current_user

from app.blueprints.auth import role_required
from app.models import TeacherStudentAssignment, User

teacher_bp = Blueprint("teacher", __name__, url_prefix="/teacher")


def _get_authorized_students(teacher_id: int, search_query: str = "") -> list[User]:
    """Fetch only students explicitly assigned to this teacher."""
    query = (
        User.query.join(
            TeacherStudentAssignment,
            TeacherStudentAssignment.student_id == User.id,
        )
        .filter(
            TeacherStudentAssignment.teacher_id == teacher_id,
            User.role == "student",
        )
        .order_by(User.full_name.asc())
    )
    if search_query:
        like_term = f"%{search_query}%"
        query = query.filter(
            (User.full_name.ilike(like_term)) | (User.username.ilike(like_term))
        )
    return query.all()


@teacher_bp.route("/dashboard")
@role_required("teacher")
def dashboard():
    services = current_app.extensions["eduadapt_services"]
    search_query = request.args.get("q", "").strip()
    students = _get_authorized_students(current_user.id, search_query=search_query)

    student_rows = []
    total_class_attempts = 0
    total_class_correct = 0
    skill_totals: dict[str, dict] = {}
    students_needing_support = 0

    for stu in students:
        analytics = services.get_student_analytics(stu.student_key)
        total_class_attempts += analytics["total_attempts"]
        total_class_correct += analytics["correct_count"]
        needs_support = len(analytics["weak_skills"]) > 0
        if needs_support:
            students_needing_support += 1

        for sk in analytics["skills_ranked"]:
            sid = sk["skill_id"]
            if sid not in skill_totals:
                skill_totals[sid] = {
                    "skill_id": sid,
                    "skill_name": sk["skill_name"],
                    "mastery_sum": 0.0,
                    "student_count": 0,
                    "attempts": 0,
                }
            if sk["attempts"] > 0:
                skill_totals[sid]["mastery_sum"] += sk["mastery"]
                skill_totals[sid]["student_count"] += 1
                skill_totals[sid]["attempts"] += sk["attempts"]

        student_rows.append(
            {
                "id": stu.id,
                "username": stu.username,
                "full_name": stu.full_name,
                "total_attempts": analytics["total_attempts"],
                "accuracy_pct": analytics["accuracy_pct"],
                "weak_count": len(analytics["weak_skills"]),
                "weak_names": [w["skill_name"] for w in analytics["weak_skills"]],
                "needs_support": needs_support,
            }
        )

    class_accuracy = (
        round((total_class_correct / total_class_attempts) * 100.0, 1)
        if total_class_attempts > 0
        else None
    )

    skill_summary = []
    for entry in skill_totals.values():
        avg_m = (
            round((entry["mastery_sum"] / entry["student_count"]) * 100.0, 1)
            if entry["student_count"] > 0
            else None
        )
        skill_summary.append(
            {
                "skill_id": entry["skill_id"],
                "skill_name": entry["skill_name"],
                "avg_mastery_pct": avg_m,
                "attempts": entry["attempts"],
            }
        )
    skill_summary.sort(
        key=lambda x: (x["avg_mastery_pct"] is None, x["avg_mastery_pct"] or 100.0)
    )

    return render_template(
        "teacher/dashboard.html",
        students=student_rows,
        search_query=search_query,
        total_students=len(students),
        total_class_attempts=total_class_attempts,
        class_accuracy=class_accuracy,
        students_needing_support=students_needing_support,
        skill_summary=skill_summary,
    )


@teacher_bp.route("/student/<int:student_id>")
@role_required("teacher")
def student_detail(student_id: int):
    """View individual progress only if the student is assigned to current_user."""
    assignment = TeacherStudentAssignment.query.filter_by(
        teacher_id=current_user.id, student_id=student_id
    ).first()
    if assignment is None:
        abort(403)

    student = User.query.filter_by(id=student_id, role="student").first_or_404()
    services = current_app.extensions["eduadapt_services"]
    analytics = services.get_student_analytics(student.student_key)

    top_skill_id = (
        analytics["skills_ranked"][0]["skill_id"]
        if analytics["skills_ranked"]
        else services.question_bank.list_skill_ids()[0]
    )
    insights = services.get_prediction_insights(
        student_key=student.student_key,
        target_skill_id=top_skill_id,
        n_mc_passes=10,
        ig_steps=20,
    )

    return render_template(
        "teacher/student_detail.html",
        student={
            "id": student.id,
            "username": student.username,
            "full_name": student.full_name,
            "email": student.email,
        },
        analytics=analytics,
        insights=insights,
    )
