from collections.abc import Sequence
from dataclasses import dataclass

from rag_eval.models import Label, Report
from rag_eval.stats import Estimate, wilson_ci


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class Agreement:
    """How often the judge agrees with the human labels on one metric."""

    metric: str
    accuracy: Estimate
    kappa: float | None  # None when both sides always give the same class
    both_true: int
    both_false: int
    human_only: int  # human says true, judge says false
    judge_only: int  # judge says true, human says false
    disagreements: tuple[str, ...]


# Label field -> report metric, and the score that counts as "true".
_METRICS = {"correct": "correctness", "faithful": "faithfulness"}


def calibrate(labels: Sequence[Label], report: Report) -> list[Agreement]:
    if report.judge is None:
        raise CalibrationError("the report has no judge scores; build it with --judge")
    by_id = {q.id: q for q in report.questions}
    unknown = [label.id for label in labels if label.id not in by_id]
    if unknown:
        raise CalibrationError(f"labels for questions not in the report: {', '.join(unknown)}")

    results = []
    for field, metric in _METRICS.items():
        pairs: list[tuple[str, bool, bool]] = []
        for label in labels:
            human = getattr(label, field)
            score = by_id[label.id].scores.get(metric)
            # Skipped metrics (abstentions, unanswerable questions) have no score.
            if human is None or score is None:
                continue
            pairs.append((label.id, human, score == 1.0))
        if pairs:
            results.append(_agreement(metric, pairs))
    if not results:
        raise CalibrationError("no label matches a judge score")
    return results


def _agreement(metric: str, pairs: Sequence[tuple[str, bool, bool]]) -> Agreement:
    humans = [h for _, h, _ in pairs]
    judges = [j for _, _, j in pairs]
    agree = [1.0 if h == j else 0.0 for _, h, j in pairs]
    return Agreement(
        metric=metric,
        accuracy=wilson_ci(agree),
        kappa=cohen_kappa(humans, judges),
        both_true=sum(h and j for h, j in zip(humans, judges, strict=True)),
        both_false=sum(not h and not j for h, j in zip(humans, judges, strict=True)),
        human_only=sum(h and not j for h, j in zip(humans, judges, strict=True)),
        judge_only=sum(j and not h for h, j in zip(humans, judges, strict=True)),
        disagreements=tuple(i for i, h, j in pairs if h != j),
    )


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Agreement between two binary raters, corrected for chance.

    Returns None when expected agreement is 1 (both raters always give the same
    single class), where kappa is 0/0.
    """
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two non-empty sequences of the same length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def render_calibration(rows: Sequence[Agreement], report: Report) -> str:
    assert report.judge is not None
    lines = [
        f"# Judge calibration: {report.judge.model} (prompt v{report.judge.prompt_version})",
        "",
        "| Metric | n | Accuracy | Cohen's kappa | Both yes | Both no "
        "| Human yes, judge no | Judge yes, human no |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        a = r.accuracy
        kappa = "n/a" if r.kappa is None else f"{r.kappa:.2f}"
        lines.append(
            f"| {r.metric} | {a.n} | {a.mean:.2f} [{a.ci_low:.2f}, {a.ci_high:.2f}] | {kappa} "
            f"| {r.both_true} | {r.both_false} | {r.human_only} | {r.judge_only} |"
        )
    lines.append("")
    for r in rows:
        if r.disagreements:
            lines.append(f"Disagreements on {r.metric}: {', '.join(r.disagreements)}")
    lines += [
        "",
        "Accuracy uses a Wilson interval. Faithfulness counts as yes only when every "
        "claim is supported. Kappa is n/a when both sides always give the same answer.",
        "",
    ]
    return "\n".join(lines)
