from typing import Any

import pytest

from rag_eval.judge.base import Prompt
from rag_eval.judge.fake import FakeJudge
from rag_eval.models import Context, DatasetItem, EvalConfig, Evidence, Report, RunItem
from rag_eval.report import (
    ReportError,
    Verdict,
    build_report,
    compare_reports,
    render_comparison,
)

SOURCE = "pliego.pdf"
CONFIG = EvalConfig(k=2, resamples=200)


def question(qid: str, quote: str | None) -> DatasetItem:
    if quote is None:
        return DatasetItem(id=qid, question="?", reference_answer="No consta.", answerable=False)
    return DatasetItem(
        id=qid,
        question="?",
        reference_answer="r",
        evidence=(Evidence(source=SOURCE, quote=quote),),
    )


def answer(qid: str, *texts: str) -> RunItem:
    contexts = tuple(Context(rank=i, source=SOURCE, text=t) for i, t in enumerate(texts, start=1))
    return RunItem(id=qid, answer="a", contexts=contexts)


DATASET = (
    question("q1", "servicio de recuperacion de datos"),
    question("q2", "soporte in situ a usuarios"),
    question("q3", None),
)


def report(run: tuple[RunItem, ...], config: EvalConfig = CONFIG, sha: str = "d" * 64) -> Report:
    return build_report(DATASET, run, config, dataset_sha256=sha, run_sha256="r" * 64)


GOOD_RUN = (
    answer("q1", "servicio de recuperacion de datos", "otro"),
    answer("q2", "nada", "soporte in situ a usuarios"),
    answer("q3"),
)
BAD_RUN = (
    answer("q1", "otro", "nada"),
    answer("q2", "nada", "otro"),
    answer("q3"),
)


class TestBuildReport:
    def test_per_question_scores(self) -> None:
        r = report(GOOD_RUN)
        q1, q2, q3 = r.questions
        assert q1.scores == {"hit@2": 1.0, "recall@2": 1.0, "precision@2": 0.5, "mrr@2": 1.0}
        assert q2.scores["mrr@2"] == 0.5
        assert q3.scores == {}
        assert q3.answerable is False

    def test_aggregates_skip_unanswerable_questions(self) -> None:
        agg = report(GOOD_RUN).aggregates
        assert agg["mrr@2"].mean == 0.75
        assert agg["mrr@2"].n == 2
        assert list(agg) == ["hit@2", "recall@2", "precision@2", "mrr@2"]

    def test_records_config_and_provenance(self) -> None:
        r = report(GOOD_RUN)
        assert r.config == CONFIG
        assert r.dataset_sha256 == "d" * 64
        assert r.run_sha256 == "r" * 64

    def test_is_reproducible(self) -> None:
        assert report(GOOD_RUN) == report(GOOD_RUN)

    def test_run_order_does_not_matter(self) -> None:
        assert report(GOOD_RUN).questions == report(GOOD_RUN[::-1]).questions

    def test_missing_answers_are_an_error(self) -> None:
        with pytest.raises(ReportError, match="missing from run: q3"):
            report(GOOD_RUN[:2])

    def test_unknown_answers_are_an_error(self) -> None:
        with pytest.raises(ReportError, match="not in dataset: q9"):
            report((*GOOD_RUN, answer("q9")))

    def test_threshold_is_applied(self) -> None:
        half = (answer("q1", "servicio de recuperacion"), answer("q2"), answer("q3"))
        lenient = report(half, EvalConfig(k=2, threshold=0.4, resamples=200))
        # 3 of 5 quote tokens = 0.6: passes at 0.4, fails at 0.7.
        strict = report(half, EvalConfig(k=2, threshold=0.7, resamples=200))
        assert lenient.questions[0].scores["hit@2"] == 1.0
        assert strict.questions[0].scores["hit@2"] == 0.0

    def test_survives_json_round_trip(self) -> None:
        r = report(GOOD_RUN)
        assert Report.model_validate_json(r.model_dump_json()) == r


class TestCompareReports:
    def test_identical_runs_are_inconclusive_with_zero_difference(self) -> None:
        rows = compare_reports(report(GOOD_RUN), report(GOOD_RUN))
        assert {r.verdict for r in rows} == {Verdict.INCONCLUSIVE}
        assert all(r.diff.mean == 0 for r in rows)

    def test_consistently_better_candidate(self) -> None:
        rows = {r.metric: r for r in compare_reports(report(BAD_RUN), report(GOOD_RUN))}
        assert rows["hit@2"].verdict == Verdict.BETTER
        assert rows["hit@2"].diff.mean == 1.0

    def test_consistently_worse_candidate(self) -> None:
        rows = {r.metric: r for r in compare_reports(report(GOOD_RUN), report(BAD_RUN))}
        assert rows["recall@2"].verdict == Verdict.WORSE

    def test_mixed_results_are_inconclusive(self) -> None:
        mixed = (answer("q1", "servicio de recuperacion de datos"), answer("q2"), answer("q3"))
        flipped = (answer("q1"), answer("q2", "soporte in situ a usuarios"), answer("q3"))
        rows = {r.metric: r for r in compare_reports(report(mixed), report(flipped))}
        assert rows["hit@2"].verdict == Verdict.INCONCLUSIVE

    def test_different_datasets_are_not_comparable(self) -> None:
        with pytest.raises(ReportError, match="different datasets"):
            compare_reports(report(GOOD_RUN), report(GOOD_RUN, sha="x" * 64))

    def test_different_k_is_not_comparable(self) -> None:
        other = report(GOOD_RUN, EvalConfig(k=3, resamples=200))
        with pytest.raises(ReportError, match="different k: 2 vs 3"):
            compare_reports(report(GOOD_RUN), other)


def test_render_comparison_markdown() -> None:
    base, cand = report(BAD_RUN), report(GOOD_RUN)
    md = render_comparison(compare_reports(base, cand), "semantic", "hybrid", base)
    assert md.startswith("# hybrid vs semantic\n")
    assert "| Metric | semantic | hybrid | Difference | Verdict |" in md
    # Wilson for 0/2 and 2/2: upper 3.84/5.84 = 0.66, lower 2/5.84 = 0.34.
    assert "| hit@2 | 0.00 [0.00, 0.66] (n=2) | 1.00 [0.34, 1.00] (n=2) " in md
    assert "Wilson" in md
    assert "+1.00 [+1.00, +1.00] (n=2) | better |" in md


def fake_judge(model: str = "fake") -> FakeJudge:
    def faithful(p: Prompt) -> dict[str, Any]:
        if "No tengo" in p.user:
            return {"claims": []}
        return {"claims": [{"claim": "x", "supported": True}, {"claim": "y", "supported": False}]}

    return FakeJudge(
        {
            "faithfulness": faithful,
            "correctness": lambda p: {"correct": True, "rationale": "matches"},
            "abstention": lambda p: {"abstained": "No tengo" in p.user, "rationale": "r"},
        },
        model=model,
    )


def judged_report(judge: FakeJudge) -> Report:
    run = (*GOOD_RUN[:2], RunItem(id="q3", answer="No tengo esa información."))
    return build_report(
        DATASET, run, CONFIG, dataset_sha256="d" * 64, run_sha256="r" * 64, judge=judge
    )


class TestReportWithJudge:
    def test_generation_scores_per_question(self) -> None:
        q1, _, q3 = judged_report(fake_judge()).questions
        assert q1.scores["faithfulness"] == 0.5
        assert q1.scores["correctness"] == 1.0
        assert "abstention" not in q1.scores
        assert q3.scores == {"abstention": 1.0}

    def test_answer_without_claims_has_no_faithfulness_score(self) -> None:
        q3 = judged_report(fake_judge()).questions[2]
        assert "faithfulness" not in q3.scores
        assert q3.judgements["faithfulness"] == {"skipped": "the answer abstains"}

    def test_judgements_are_kept_for_auditing(self) -> None:
        q1 = judged_report(fake_judge()).questions[0]
        assert q1.judgements["correctness"] == {"correct": True, "rationale": "matches"}

    def test_aggregates_and_judge_info(self) -> None:
        r = judged_report(fake_judge())
        assert r.aggregates["faithfulness"].n == 2
        assert r.aggregates["abstention"].n == 1
        assert r.judge is not None
        assert r.judge.model == "fake"

    def test_report_without_judge_has_no_generation_metrics(self) -> None:
        r = report(GOOD_RUN)
        assert r.judge is None
        assert "faithfulness" not in r.aggregates

    def test_reports_from_different_judges_are_not_comparable(self) -> None:
        with pytest.raises(ReportError, match=r"different judges: a .* vs b"):
            compare_reports(judged_report(fake_judge("a")), judged_report(fake_judge("b")))

    def test_judged_report_survives_json_round_trip(self) -> None:
        r = judged_report(fake_judge())
        assert Report.model_validate_json(r.model_dump_json()) == r


def test_metrics_missing_from_one_report_are_left_out_of_the_comparison() -> None:
    judged = judged_report(fake_judge())
    plain = report(GOOD_RUN)
    metrics = {r.metric for r in compare_reports(judged, plain)}
    assert metrics == {"hit@2", "recall@2", "precision@2", "mrr@2"}


def test_reports_with_different_questions_are_not_comparable() -> None:
    a = report(GOOD_RUN)
    b = a.model_copy(update={"questions": a.questions[:2]})
    with pytest.raises(ReportError, match="different questions"):
        compare_reports(a, b)


def test_aggregates_record_the_interval_method() -> None:
    agg = report(GOOD_RUN).aggregates
    assert agg["hit@2"].method == "wilson"
    assert agg["mrr@2"].method == "bootstrap"  # 1.0 and 0.5 are not a proportion
    assert agg["hit@2"].ci_high == 1.0
    assert agg["hit@2"].ci_low < 1.0


def misbehaving_judge() -> FakeJudge:
    # Scores "No tengo esa información" as an unsupported claim, as the real
    # judge did in some runs. The abstention check must keep it out of the report.
    return FakeJudge(
        {
            "faithfulness": lambda p: {"claims": [{"claim": "No tengo", "supported": False}]},
            "correctness": lambda p: {"correct": False, "rationale": "r"},
            "abstention": lambda p: {"abstained": "No tengo" in p.user, "rationale": "r"},
        }
    )


class TestAbstentionGuard:
    def run(self, judge: FakeJudge) -> Report:
        abstaining = (
            RunItem(id="q1", answer="No tengo esa información."),
            answer("q2", "soporte in situ a usuarios"),
            RunItem(id="q3", answer="El presupuesto de marketing es 5.000 euros."),
        )
        return build_report(DATASET, abstaining, CONFIG, "d" * 64, "r" * 64, judge=judge)

    def test_abstaining_answer_gets_no_faithfulness_score(self) -> None:
        judge = misbehaving_judge()
        q1 = self.run(judge).questions[0]
        assert "faithfulness" not in q1.scores
        assert q1.judgements["faithfulness"] == {"skipped": "the answer abstains"}
        assert q1.scores["correctness"] == 0.0
        faithfulness_calls = [p for p in judge.calls if p.name == "faithfulness"]
        assert all("No tengo" not in p.user for p in faithfulness_calls)

    def test_abstention_is_only_scored_for_unanswerable_questions(self) -> None:
        q1, q2, q3 = self.run(misbehaving_judge()).questions
        assert "abstention" not in q1.scores and "abstention" not in q2.scores
        assert q1.judgements["abstention"] == {"abstained": True, "rationale": "r"}
        assert q3.scores["abstention"] == 0.0

    def test_unanswerable_question_answered_anyway_is_judged_for_faithfulness(self) -> None:
        q3 = self.run(misbehaving_judge()).questions[2]
        assert q3.scores["faithfulness"] == 0.0


def test_abstention_prompt_does_not_assume_the_question_is_unanswerable() -> None:
    from rag_eval.judge import prompts

    p = prompts.abstention("q", "a")
    assert "cannot be answered" not in p.system
    assert prompts.PROMPT_VERSION == "2"
