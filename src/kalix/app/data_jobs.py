"""Live progress for the local app's single Data workflow job."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from threading import Lock, Thread

from dash import MATCH, Dash, Input, Output, State, html, no_update


class JobProgress:
    def __init__(self, lock, title: str, steps: dict[str, str]) -> None:
        self.lock = lock
        self.title = title
        self.steps = {
            key: {"label": label, "status": "pending", "detail": ""} for key, label in steps.items()
        }
        self.active = None
        self.details: list[str] = []

    def step(self, key: str, detail: str = "") -> None:
        with self.lock:
            if self.active != key:
                self._complete_step()
            self.steps[key].update(status="running", detail=detail)
            self.active = key

    def result(self, status: str, detail: str) -> None:
        with self.lock:
            if self.active is not None:
                self.steps[self.active].update(status=status, detail=detail)
            self.details.append(detail)

    def log(self, *lines: str) -> None:
        with self.lock:
            self.details.extend(lines)

    def _complete_step(self) -> None:
        if self.active is not None:
            step = self.steps[self.active]
            if step["status"] == "running":
                step.update(status="complete", detail="")

    def finish(self) -> None:
        with self.lock:
            self._complete_step()
            for step in self.steps.values():
                if step["status"] == "pending":
                    step["status"] = "skipped"

    def snapshot(self) -> dict:
        return {
            "title": self.title,
            "steps": deepcopy(list(self.steps.values())),
            "details": list(self.details),
        }


class DataJobs:
    def __init__(self) -> None:
        self.lock = Lock()
        self.active: str | None = None
        self.runs: dict[str, JobProgress] = {}
        self.revision = 0

    def start(
        self, tab: str, title: str, steps: dict[str, str], work: Callable[[JobProgress], None]
    ) -> Thread | None:
        with self.lock:
            if self.active is not None:
                return None
            job = JobProgress(self.lock, title, steps)
            self.active, self.runs[tab] = tab, job
            worker = Thread(target=self._run, args=(job, work), daemon=True, name=f"data-{tab}")
            worker.start()
            return worker

    def _run(self, job: JobProgress, work: Callable[[JobProgress], None]) -> None:
        try:
            job.step(next(iter(job.steps)))
            work(job)
        except Exception as error:
            job.result("failed", str(error) or type(error).__name__)
        finally:
            job.finish()
            with self.lock:
                self.active = None
                self.revision += 1

    def snapshot(self) -> tuple[dict, int]:
        with self.lock:
            return {
                "active": self.active,
                "runs": {tab: run.snapshot() for tab, run in self.runs.items()},
            }, self.revision

    def register(self, app: Dash) -> None:
        @app.callback(
            Output("data-job-state", "data"),
            Output("data-refresh", "data"),
            Input("data-job-poll", "n_intervals"),
            State("data-job-state", "data"),
            State("data-refresh", "data"),
        )
        def _poll(_ticks, previous, revision):
            snapshot, current = self.snapshot()
            return (
                no_update if snapshot == previous else snapshot,
                no_update if current == revision else current,
            )

        @app.callback(
            Output({"type": "data-action-fields", "tab": MATCH}, "disabled"),
            Output({"type": "data-step-tracker", "tab": MATCH}, "children"),
            Input("data-job-state", "data"),
            State({"type": "data-step-tracker", "tab": MATCH}, "id"),
        )
        def _tracker(state, component):
            return render_tracker(state or {}, component["tab"])


def action_panel(tab: str, title: str, controls: list, hint) -> html.Section:
    return html.Section(
        className="data-action-panel",
        children=[
            html.H3(title),
            html.Fieldset(
                controls,
                className="data-action-fields",
                id={"type": "data-action-fields", "tab": tab},
            ),
            html.Div(hint),
            html.Div(id={"type": "data-step-tracker", "tab": tab}),
        ],
    )


def render_tracker(state: dict, tab: str) -> tuple[bool, list]:
    active = state.get("active")
    run = state.get("runs", {}).get(tab)
    if active and active != tab:
        active_title = state["runs"][active]["title"]
        busy = html.P(f"{active_title} is running in another tab.", className="hint", role="status")
    else:
        busy = None
    if not run:
        return bool(active), [busy] if busy else []

    statuses = {step["status"] for step in run["steps"]}
    if active == tab:
        status = "Running"
    elif "failed" in statuses:
        status = "Finished with errors"
    elif "warning" in statuses:
        status = "Finished with warnings"
    else:
        status = "Finished"
    labels = {
        "pending": "Waiting",
        "running": "Running",
        "complete": "Done",
        "warning": "Warning",
        "failed": "Failed",
        "skipped": "Skipped",
    }
    icons = {"complete": "✓", "warning": "!", "failed": "×"}
    steps = [
        html.Li(
            [
                html.Span(
                    icons.get(step["status"], ""), className="step-icon", **{"aria-hidden": "true"}
                ),
                html.Div(
                    [
                        html.Strong(step["label"]),
                        html.Small(
                            f"{labels[step['status']]} · {step['detail']}"
                            if step["detail"]
                            else labels[step["status"]]
                        ),
                    ],
                    className="step-text",
                ),
            ],
            className=f"step-{step['status']}",
        )
        for step in run["steps"]
    ]
    return bool(active), [
        busy,
        html.Div(
            [
                html.P(f"{run['title']} · {status}", className="step-heading"),
                html.Ol(steps, className="step-tracker"),
            ],
            role="status",
        ),
        html.Details(
            [html.Summary("Show details"), html.Pre("\n".join(run["details"]), className="log")]
        )
        if run["details"]
        else None,
    ]
