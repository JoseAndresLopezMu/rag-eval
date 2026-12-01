import pytest

from rag_eval.calibration import CalibrationError, calibrate, cohen_kappa, render_calibration
from rag_eval.models import EvalConfig, JudgeInfo, Label, QuestionResult, Report


def result(qid: str, **scores: float) -> QuestionResult:
    return QuestionResult(id=qid, answerable=True, scores=scores)


def make_report(*questions: QuestionResult, judge: bool = True) -> Report:
    return Report(
        rag_eval_version="0",
        git_commit=None,
        dataset_sha256="d" * 64,
        run_sha256="r" * 64,
        config=EvalConfig(),
        judge=JudgeInfo(model="m", prompt_version="3") if judge else None,
        aggregates={},
        questions=questions,
    )


class TestCohenKappa:
    def test_perfect_agreement(self) -> None:
        assert cohen_kappa([True, False, True], [True, False, True]) == 1.0

    def test_hand_computed_value(self) -> None:
        # observed 3/4; p_human 1/2, p_judge 1/4; expected 1/2*1/4 + 1/2*3/4 = 1/2;
        # kappa = (3/4 - 1/2) / (1 - 1/2) = 0.5
        assert cohen_kappa([True, True, False, False], [True, False, False, False]) == 0.5

    def test_agreement_at_chance_level_is_zero(self) -> None:
        # observed 1/2; p = 1/2 on both sides; expected 1/2
        assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0

    def test_systematic_disagreement_is_negative(self) -> None:
        assert cohen_kappa([True, False], [False, True]) == -1.0

    def test_high_accuracy_can_give_low_kappa(self) -> None:
        # 9/10 agree, but almost everything is "yes": the kappa paradox the SPEC warns about.
        # expected 1 * 0.9 + 0 * 0.1 = 0.9, so kappa = (0.9 - 0.9) / 0.1 = 0
        human = [True] * 10
        judge = [True] * 9 + [False]
        assert cohen_kappa(human, judge) == pytest.approx(0.0)

    def test_undefined_when_both_always_say_the_same_class(self) -> None:
        assert cohen_kappa([True, True], [True, True]) is None

    @pytest.mark.parametrize(("a", "b"), [([], []), ([True], [True, False])])
    def test_rejects_bad_input(self, a: list[bool], b: list[bool]) -> None:
        with pytest.raises(ValueError, match="same length"):
            cohen_kappa(a, b)


class TestCalibrate:
    def test_counts_confusion_matrix_and_disagreements(self) -> None:
        report = make_report(
            result("q1", correctness=1.0),
            result("q2", correctness=0.0),
            result("q3", correctness=1.0),
            result("q4", correctness=0.0),
        )
        labels = [
            Label(id="q1", correct=True),
            Label(id="q2", correct=False),
            Label(id="q3", correct=False),
            Label(id="q4", correct=True),
        ]
        (row,) = calibrate(labels, report)
        assert row.metric == "correctness"
        assert row.accuracy.mean == 0.5
        assert row.accuracy.n == 4
        assert (row.both_true, row.both_false, row.human_only, row.judge_only) == (1, 1, 1, 1)
        assert row.disagreements == ("q3", "q4")

    def test_faithful_means_every_claim_supported(self) -> None:
        report = make_report(result("q1", faithfulness=1.0), result("q2", faithfulness=0.75))
        labels = [Label(id="q1", faithful=True), Label(id="q2", faithful=True)]
        (row,) = calibrate(labels, report)
        assert row.metric == "faithfulness"
        assert row.disagreements == ("q2",)

    def test_skips_metrics_the_judge_did_not_score(self) -> None:
        # q2 abstained: the report has no faithfulness for it.
        report = make_report(
            result("q1", correctness=1.0, faithfulness=1.0), result("q2", correctness=0.0)
        )
        labels = [
            Label(id="q1", correct=True, faithful=True),
            Label(id="q2", correct=False, faithful=True),
        ]
        rows = {r.metric: r for r in calibrate(labels, report)}
        assert rows["correctness"].accuracy.n == 2
        assert rows["faithfulness"].accuracy.n == 1

    def test_labels_without_a_field_are_ignored_for_that_metric(self) -> None:
        report = make_report(result("q1", correctness=1.0, faithfulness=1.0))
        rows = calibrate([Label(id="q1", correct=True)], report)
        assert [r.metric for r in rows] == ["correctness"]

    def test_report_without_judge_is_an_error(self) -> None:
        with pytest.raises(CalibrationError, match="--judge"):
            calibrate([Label(id="q1", correct=True)], make_report(judge=False))

    def test_unknown_ids_are_an_error(self) -> None:
        report = make_report(result("q1", correctness=1.0))
        with pytest.raises(CalibrationError, match="q9"):
            calibrate([Label(id="q9", correct=True)], report)

    def test_no_comparable_pair_is_an_error(self) -> None:
        report = make_report(result("q1", hit=1.0))
        with pytest.raises(CalibrationError, match="no label"):
            calibrate([Label(id="q1", correct=True)], report)


def test_render_shows_judge_kappa_and_disagreements() -> None:
    report = make_report(result("q1", correctness=1.0), result("q2", correctness=1.0))
    rows = calibrate([Label(id="q1", correct=True), Label(id="q2", correct=False)], report)
    text = render_calibration(rows, report)
    assert "m (prompt v3)" in text
    # Judge always says yes, so expected agreement is 1/2 and kappa is 0.
    assert "| correctness | 2 | 0.50 [" in text
    assert "| 0.00 | 1 | 0 | 0 | 1 |" in text
    assert "Disagreements on correctness: q2" in text


def test_render_marks_undefined_kappa() -> None:
    report = make_report(result("q1", correctness=1.0))
    text = render_calibration(calibrate([Label(id="q1", correct=True)], report), report)
    assert "| n/a |" in text
    assert "Disagreements" not in text
