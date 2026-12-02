"""Single-page web demo.

    python -m checker.web.app             # live APIs (needs .env)
    CHECKER_OFFLINE=1 python -m checker.web.app   # demo data, no keys needed
"""

from __future__ import annotations

import os

from flask import Flask, render_template, request

from checker.config import build_pipeline, load_dotenv
from checker.models import Conjecture
from checker.report import STATUS_TEXT


def create_app(offline: bool | None = None) -> Flask:
    load_dotenv()
    if offline is None:
        offline = os.environ.get("CHECKER_OFFLINE") == "1"
    app = Flask(__name__)
    pipeline = build_pipeline(offline=offline)

    @app.get("/")
    def index():
        return render_template("index.html", report=None, offline=offline, form={})

    @app.post("/check")
    def check():
        statement = (request.form.get("statement") or "").strip()
        source = (request.form.get("source") or "").strip() or None
        if not statement:
            return render_template("index.html", report=None, offline=offline,
                                   form=request.form, error="Enter a conjecture."), 400
        report = pipeline.run(Conjecture(statement, source=source))
        return render_template("index.html", report=report, offline=offline,
                               form=request.form, status_text=STATUS_TEXT)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
