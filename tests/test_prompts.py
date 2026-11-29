import pytest

from rag_eval.judge import prompts
from rag_eval.judge.base import CorrectnessJudgement, JudgeError, Prompt
from rag_eval.judge.fake import FakeJudge
from rag_eval.models import Context


def ctx(text: str, source: str = "pliego.pdf", page: int | None = None) -> Context:
    return Context(rank=1, source=source, page=page, text=text)


def test_faithfulness_prompt_numbers_contexts_and_names_their_source() -> None:
    p = prompts.faithfulness("respuesta", [ctx("primero", page=3), ctx("segundo", "oferta.docx")])
    assert p.name == "faithfulness"
    assert p.version == prompts.PROMPT_VERSION
    assert "[1] (pliego.pdf, p. 3)\nprimero\n\n[2] (oferta.docx)\nsegundo" in p.user
    assert p.user.endswith("ANSWER:\nrespuesta")


def test_source_lets_the_judge_attribute_unnamed_figures() -> None:
    # Regression: the TechnoRack SLA chunk says "30 minutos" but never names the
    # company; only its file does. The generator sees the file name, so the
    # judge must see it too, or "TechnoRack ofrece 30 minutos" looks unsupported.
    chunk = ctx(
        "- Tiempo de respuesta ante incidencias críticas: 30 minutos",
        "oferta_technorack_solutions.docx",
    )
    p = prompts.faithfulness("TechnoRack ofrece 30 minutos.", [chunk])
    assert "(oferta_technorack_solutions.docx)\n- Tiempo de respuesta" in p.user
    assert "file name" in p.system


def test_faithfulness_prompt_without_contexts() -> None:
    assert "(no context)" in prompts.faithfulness("x", []).user


def test_correctness_prompt_includes_reference() -> None:
    p = prompts.correctness("¿Pregunta?", "respuesta", "referencia")
    assert "REFERENCE ANSWER:\nreferencia" in p.user


@pytest.mark.parametrize(
    "prompt",
    [
        prompts.faithfulness("a", [ctx("c")]),
        prompts.correctness("q", "a", "r"),
        prompts.abstention("q", "a"),
    ],
)
def test_prompts_ask_for_json(prompt: Prompt) -> None:
    assert "single JSON object" in prompt.system


def test_fake_judge_validates_and_records_calls() -> None:
    judge = FakeJudge({"correctness": lambda p: {"correct": True, "rationale": "ok"}})
    prompt = prompts.correctness("q", "a", "r")
    assert judge.ask(prompt, CorrectnessJudgement) == CorrectnessJudgement(
        correct=True, rationale="ok"
    )
    assert judge.calls == [prompt]


def test_fake_judge_without_handler_fails() -> None:
    with pytest.raises(JudgeError, match="no fake handler"):
        FakeJudge({}).ask(prompts.abstention("q", "a"), CorrectnessJudgement)
