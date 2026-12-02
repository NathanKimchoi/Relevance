"""Web page and JSON API.

    python -m checker.web.app                      # live APIs (needs .env)
    CHECKER_OFFLINE=1 python -m checker.web.app    # demo data, no keys needed
    CHECKER_INDEX_FILE=index.json python -m checker.web.app   # our own index

Pages:   GET /            form
         POST /jobs       start a check in the background -> redirect to /jobs/<id>
         GET /jobs/<id>   progress (refreshes itself), then the report
         POST /feedback   "this verdict is right/wrong" -> appended to CHECKER_FEEDBACK_FILE
API:     POST /api/check  {"statement": "...", "source": "..."} -> report JSON (waits for it)
         POST /api/jobs   same body -> {"job": id};  GET /api/jobs/<id> -> status/report

Checks run one at a time (see Pipeline); jobs waiting their turn say so.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from checker.models import Conjecture, Report
from checker.pipeline import Pipeline
from checker.report import (
    DISCLAIMER,
    STATUS_TEXT,
    confidence_words,
    paper_facts,
    problems,
    safe_link,
    to_dict,
)
from checker.settings import Settings, load_dotenv
from checker.wiring import build_pipeline

MAX_STATEMENT_CHARS = 2000
MAX_SOURCE_CHARS = 500
MAX_JOBS_KEPT = 200  # finished jobs kept in memory; older ones are forgotten
MAX_PENDING_JOBS = 20  # jobs waiting or running; more are refused with 503
FEEDBACK_LABELS = {"proves", "disproves", "implies", "partial", "related", "unrelated"}


class Busy(Exception):
    """Too many checks are already waiting."""


@dataclass
class Job:
    id: str
    conjecture: Conjecture
    stage: str = "Queued"
    report: Report | None = None
    error: str | None = None
    started: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def done(self) -> bool:
        return self.report is not None or self.error is not None


class JobStore:
    """In-memory jobs, each run on its own thread (the pipeline queues them)."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def start(self, conjecture: Conjecture) -> Job:
        job = Job(uuid.uuid4().hex[:12], conjecture)
        with self.lock:
            pending = sum(not j.done for j in self.jobs.values())
            if pending >= MAX_PENDING_JOBS:
                raise Busy(f"{pending} checks are already waiting; try again in a few minutes.")
            self.jobs[job.id] = job
            finished = [k for k, j in self.jobs.items() if j.done]
            for old in finished[: max(0, len(finished) - MAX_JOBS_KEPT)]:
                del self.jobs[old]  # only finished jobs are dropped, oldest first
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: Job) -> None:
        def progress(stage: str) -> None:
            job.stage = stage

        try:
            job.report = self.pipeline.run(job.conjecture, progress).report
        except Exception as exc:  # setup errors (e.g. missing key) end the job, not the server
            job.error = str(exc)

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)


def _read_input(data: object) -> tuple[Conjecture | None, str | None]:
    if not hasattr(data, "get"):  # e.g. a JSON list or string instead of an object
        return None, 'Send a JSON object like {"statement": "..."}.'
    raw_statement, raw_source = data.get("statement"), data.get("source")
    if not isinstance(raw_statement, str | None) or not isinstance(raw_source, str | None):
        return None, "statement and source must be text."
    statement = (raw_statement or "").strip()
    source = (raw_source or "").strip() or None
    if not statement:
        return None, "Enter a conjecture."
    if len(statement) > MAX_STATEMENT_CHARS or len(source or "") > MAX_SOURCE_CHARS:
        return None, "That input is too long."
    return Conjecture(statement, source=source), None


def create_app(
    offline: bool | None = None,
    index_file: str | None = None,
    pipeline: Pipeline | None = None,
) -> Flask:
    load_dotenv()
    settings = Settings.from_env()
    if offline is None:
        offline = os.environ.get("CHECKER_OFFLINE") == "1"
    index_file = index_file or os.environ.get("CHECKER_INDEX_FILE") or None
    pipeline = pipeline or build_pipeline(settings, offline=offline, index_file=index_file)
    jobs = JobStore(pipeline)
    feedback_path = Path(settings.feedback_file)
    feedback_lock = threading.Lock()

    app = Flask(__name__)
    app.jinja_env.globals.update(
        status_text=STATUS_TEXT, confidence_words=confidence_words, paper_facts=paper_facts,
        safe_link=safe_link, problems=problems, disclaimer=DISCLAIMER, offline=offline,
    )

    @app.get("/")
    def index():
        return render_template("index.html", form={}, job=None, error=None)

    @app.post("/jobs")
    def start_job():
        conjecture, error = _read_input(request.form)
        if conjecture is None:
            return render_template("index.html", form=request.form, job=None, error=error), 400
        try:
            job = jobs.start(conjecture)
        except Busy as exc:
            return render_template("index.html", form=request.form, job=None,
                                   error=str(exc)), 503
        return redirect(url_for("show_job", job_id=job.id), code=303)

    @app.post("/check")  # old form target: same as /jobs
    def check():
        return start_job()

    @app.get("/jobs/<job_id>")
    def show_job(job_id: str):
        job = jobs.get(job_id) or abort(404)
        form = {"statement": job.conjecture.statement, "source": job.conjecture.source or ""}
        return render_template("index.html", form=form, job=job, error=job.error)

    @app.post("/feedback")
    def feedback():
        theorem_id = request.form.get("theorem_id", "").strip()
        label = request.form.get("label", "").strip().lower()
        verdict_ok = request.form.get("verdict_ok", "")
        if not theorem_id or label not in FEEDBACK_LABELS or verdict_ok not in ("yes", "no"):
            return "Feedback needs a theorem, a verdict label and yes/no.", 400
        record = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "job": request.form.get("job", "")[:40],
            "conjecture": request.form.get("conjecture", "")[:MAX_STATEMENT_CHARS],
            "theorem_id": theorem_id[:200],
            "label": label,
            "verdict_ok": verdict_ok == "yes",
            "comment": request.form.get("comment", "")[:1000],
        }
        with feedback_lock:
            feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with feedback_path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        job_id = str(record["job"])
        if job_id and jobs.get(job_id):
            return redirect(url_for("show_job", job_id=job_id, thanks=1), code=303)
        return "Thanks, feedback saved.", 200

    # ---------------------------------------------------------------- JSON API

    def _api_input():
        conjecture, error = _read_input(request.get_json(silent=True) or {})
        return conjecture, error

    @app.post("/api/check")
    def api_check():
        conjecture, error = _api_input()
        if conjecture is None:
            return jsonify({"error": error}), 400
        try:
            report = pipeline.run(conjecture).report
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        return jsonify(to_dict(report)), 200

    @app.post("/api/jobs")
    def api_start():
        conjecture, error = _api_input()
        if conjecture is None:
            return jsonify({"error": error}), 400
        try:
            return jsonify({"job": jobs.start(conjecture).id}), 202
        except Busy as exc:
            return jsonify({"error": str(exc)}), 503

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "unknown job"}), 404
        body: dict = {"job": job.id, "done": job.done, "stage": job.stage}
        if job.error:
            body["error"] = job.error
        if job.report:
            body["report"] = to_dict(job.report)
        return jsonify(body), 200

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False,
                     threaded=True)
