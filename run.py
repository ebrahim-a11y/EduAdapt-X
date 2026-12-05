"""Entry point to run the EduAdapt-X Flask web application."""

import os
from app import create_app


def get_debug_mode() -> bool:
    """Enable debug mode only when explicitly configured for development."""
    return (
        os.getenv("FLASK_DEBUG", "").strip().lower() in ("1", "true")
        or os.getenv("FLASK_ENV", "").strip().lower() == "development"
    )


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=get_debug_mode())
