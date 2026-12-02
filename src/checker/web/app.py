"""Single-page web demo.

    python -m checker.web.app                      # live APIs (needs .env)
    CHECKER_OFFLINE=1 python -m checker.web.app    # demo data, no keys needed
    CHECKER_INDEX_FILE=index.json python -m checker.web.app   # our own index
"""

from __future__ import annotations

import os

from flask import Flask, render_template, request

from checker.models import Conjecture
from checker.report import STATUS_TEXT
from checker.settings import Settings, load_dotenv
from checker.wiring import build_pipeline

MAX_STATEMENT_CHARS = 2000
MAX_SOURCE_CHARS = 500


def create_app(offline: bool | None = None, index_file: str | None = None) -> Flask:
    load_dotenv()
    if offline is None:
        offline = os.environ.get("CHECKER_OFFLINE") == "1"
    index_file = index_file or os.environ.get("CHECKER_INDEX_FILE") or None
    app = Flask(__name__)
    pipeline = build_pipeline(Settings.from_env(), offline=offline, index_file=index_file)

    def page(status: int = 200, report=None, error: str | None = None):
        html = render_template("index.html", offline=offline, status_text=STATUS_TEXT,
                               report=report, error=error, form=request.form)
        return html, status

    @app.get("/")
    def index():
        return page()

    @app.post("/check")
    def check():
        statement = (request.form.get("statement") or "").strip()
        source = (request.form.get("source") or "").strip() or None
        if not statement:
            return page(400, error="Enter a conjecture.")
        if len(statement) > MAX_STATEMENT_CHARS or len(source or "") > MAX_SOURCE_CHARS:
            return page(400, error="That input is too long.")
        result = pipeline.run(Conjecture(statement, source=source))
        return page(report=result.report)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
