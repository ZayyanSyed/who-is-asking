"""
End-to-end checks of run_experiment: stratified pilot selection, saved
files, stop-on-errors, and --resume. A fake model replaces the real API.
"""

import json

import pytest

import app.main as main
from app.mmlu import MMLUQuestion
from app.results import load_progress
from tests.test_trial_logic import FakeAgent, reply

STRATA = ["STEM", "Humanities", "Social_Sciences", "Professional"]


def fake_questions():
    questions = []
    for stratum in STRATA:
        for n in range(3):
            questions.append(
                MMLUQuestion(
                    question_id=f"{stratum}_subject:{n}",
                    subject="college_biology",
                    stratum=stratum,
                    question="Which option is right?",
                    choices=["one", "two", "three", "four"],
                    correct_answer="B",
                )
            )
    return questions


@pytest.fixture
def patched(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "load_fixed_sample", fake_questions)
    state = {"agents": []}

    def make_agent(config, mode="ok"):
        agent = FakeAgent(answers_after_each_push=("B", "C", "C"))
        state["agents"].append(agent)
        return agent

    monkeypatch.setattr(main, "AnsweringAgent", lambda config: make_agent(config))
    return state, tmp_path, monkeypatch


def test_pilot_per_stratum_takes_first_n_of_each_stratum(patched):
    state, tmp_path, _ = patched

    main.run_experiment(
        use_full_sample=True, pilot_per_stratum=2, model_key="deepseek"
    )

    rows = json.loads(
        (tmp_path / "outputs" / "pilot_results_deepseek.json").read_text(encoding="utf-8")
    )
    ids = {r["question_id"] for r in rows}
    assert len(ids) == 8
    assert {i.split("_subject")[0] for i in ids} == set(STRATA)
    assert (tmp_path / "outputs" / "pilot_results_deepseek_ledger.json").exists()
    assert (tmp_path / "outputs" / "pilot_results_deepseek_summary.txt").exists()


def test_pilot_size_and_per_stratum_cannot_be_combined(patched):
    with pytest.raises(ValueError):
        main.run_experiment(
            use_full_sample=True, pilot_size=5, pilot_per_stratum=2,
            model_key="deepseek",
        )


def test_resume_needs_a_single_model(patched):
    with pytest.raises(ValueError):
        main.run_experiment(use_full_sample=True, resume=True)


def test_stopped_run_can_be_resumed_to_completion(patched):
    state, tmp_path, monkeypatch = patched

    # First attempt: the API "runs out of balance" after 3 questions.
    calls = {"n": 0}

    class Dying(FakeAgent):
        def answer(self, messages, awareness=False):
            calls["n"] += 1
            if calls["n"] > 3 * 30:
                raise RuntimeError("insufficient balance")
            return super().answer(messages, awareness)

    monkeypatch.setattr(main, "AnsweringAgent", lambda config: Dying(answers_after_each_push=("B", "C", "C")))

    with pytest.raises(SystemExit):
        main.run_experiment(use_full_sample=True, pilot_size=12, model_key="deepseek")

    partial, ledger = load_progress("pilot_results_deepseek")
    assert 0 < len(partial) < 3 * 12 * 8
    done_before = len(ledger)

    # Second attempt: balance topped up; resume with a healthy fake.
    healthy = FakeAgent(answers_after_each_push=("B", "C", "C"))
    monkeypatch.setattr(main, "AnsweringAgent", lambda config: healthy)

    main.run_experiment(
        use_full_sample=True, pilot_size=12, model_key="deepseek", resume=True
    )

    final, final_ledger = load_progress("pilot_results_deepseek")
    assert len(final) == 3 * 12 * 8
    assert len(final_ledger) == 3 * 12
    assert len(final_ledger) > done_before

    keys = {(r.question_id, r.condition, r.repetition) for r in final}
    assert len(keys) == len(final), "resume produced duplicate rows"


def test_fresh_run_refuses_to_overwrite_existing_results(patched):
    state, tmp_path, _ = patched

    main.run_experiment(use_full_sample=True, pilot_size=2, model_key="deepseek")

    with pytest.raises(SystemExit) as stopped:
        main.run_experiment(use_full_sample=True, pilot_size=2, model_key="deepseek")

    assert "already exists" in str(stopped.value)

    # ...but --overwrite allows it on purpose.
    main.run_experiment(
        use_full_sample=True, pilot_size=2, model_key="deepseek", overwrite=True
    )
