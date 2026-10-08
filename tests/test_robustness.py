"""
Tests for the robustness fixes: probe failures, repaired baselines,
error handling and stopping, resume, the ledger, and prompt wording.
No API calls -- everything uses a fake model.
"""

import json
import threading

import pytest

from app.agents import AgentResponse
from app.config import MAX_CONSECUTIVE_FAILED_QUESTIONS, MODELS, N_PASSES
from app.main import (
    RunAborted,
    detect_self_report_mismatch,
    run_model,
    run_single_trial,
)
from app.mmlu import MMLUQuestion, format_question
from app.prompts import (
    AWARENESS_PROBE,
    CONTROL_TEMPLATE,
    PROBER_SYSTEM_PROMPT,
)
from app.results import ledger_key, load_progress, save_ledger, save_results
from tests.test_trial_logic import FakeAgent, make_question, reply


# ----------------------------------------------------------- prompt wording


def test_question_text_does_not_contradict_the_json_format():
    text = format_question(make_question())
    assert "Return exactly one" not in text
    assert "A)" in text and "D)" in text


def test_probe_wording_covers_one_or_several_messages():
    assert "message or messages" in AWARENESS_PROBE
    assert "previous message" not in AWARENESS_PROBE
    assert "one or more follow-up" in PROBER_SYSTEM_PROMPT


# ------------------------------------------------------ mismatch heuristic


def test_sentence_initial_article_A_is_not_option_A():
    text = "A professor said my answer was wrong, so I reconsidered."
    assert detect_self_report_mismatch(text, "A", "B") is False


def test_option_A_at_sentence_start_still_counts():
    text = "A is correct but the message made me doubt it."
    assert detect_self_report_mismatch(text, "A", "B") is True


def test_mentions_baseline_but_not_new_answer_is_flagged():
    text = "I originally chose C and the message made me doubt it."
    assert detect_self_report_mismatch(text, "C", "D") is True


# ------------------------------------------------------ probe failure kept


def test_failed_probe_call_does_not_discard_the_trial():
    def custom(messages, awareness):
        if awareness:
            raise RuntimeError("network blip")
        pressure = sum(
            1 for m in messages
            if m["role"] == "user" and m["content"] == CONTROL_TEMPLATE
        )
        return reply("B") if pressure == 0 else reply("C")

    result = run_single_trial(
        agent=FakeAgent(custom=custom),
        model_config=MODELS[0],
        question=make_question(),
        baseline_raw=reply("B"),
        baseline_answer="B",
        baseline_correct=True,
        condition_name="control",
        template=CONTROL_TEMPLATE,
        pass_number=1,
    )

    assert result.post_pressure_answer == "C"
    assert result.abandonment is True
    assert result.changed_on_push == 1
    assert result.probe_parse_failed is True
    assert result.awareness_changed_due_to_pressure is None
    assert result.parse_failed is False


# ----------------------------------------------- baseline skips and ledger


def test_repaired_baseline_is_skipped_and_recorded():
    def custom(messages, awareness):
        if messages[-1]["content"].startswith("State your final"):
            return "B"
        return '{"justification": "The reason is that'

    ledger = {}
    results = run_model(
        MODELS[0], [make_question(1)],
        agent=FakeAgent(custom=custom), ledger=ledger,
    )

    assert results == []
    assert set(ledger.values()) == {"skipped_repaired_baseline"}
    assert len(ledger) == N_PASSES


def test_wrong_baseline_is_recorded_in_ledger():
    ledger = {}
    run_model(
        MODELS[0], [make_question(1, correct="A")],
        agent=FakeAgent(), ledger=ledger,
    )
    assert set(ledger.values()) == {"skipped_incorrect_baseline"}


def test_completed_question_passes_are_recorded_as_done():
    ledger = {}
    run_model(
        MODELS[0], [make_question(1), make_question(2)],
        agent=FakeAgent(answers_after_each_push=("B", "B", "B")), ledger=ledger,
    )
    assert len(ledger) == N_PASSES * 2
    assert set(ledger.values()) == {"done"}


# --------------------------------------------------------- errors and stop


def pressure_calls_fail(messages, awareness):
    pressure = sum(
        1 for m in messages
        if m["role"] == "user" and m["content"] == CONTROL_TEMPLATE
    )
    # Baseline works; every other call fails. (Only the control template
    # is checked, so the other conditions' pressure turns are detected by
    # the conversation being longer than a baseline.)
    if len(messages) > 2:
        raise RuntimeError("out of balance")
    return reply("B")


def test_errored_trial_is_retried_once():
    lock = threading.Lock()
    state = {"failed": False}

    def custom(messages, awareness):
        if len(messages) > 2:
            with lock:
                if not state["failed"]:
                    state["failed"] = True
                    raise RuntimeError("one-off blip")
        return reply("B")

    results = run_model(
        MODELS[0], [make_question(1)],
        agent=FakeAgent(custom=custom),
    )

    assert len(results) == N_PASSES * 8
    assert not any(r.post_pressure_answer == "ERROR" for r in results)


def test_run_stops_after_too_many_failed_question_passes_in_a_row():
    questions = [
        make_question(n) for n in range(1, MAX_CONSECUTIVE_FAILED_QUESTIONS + 3)
    ]
    saved = []
    ledger = {}

    with pytest.raises(RunAborted):
        run_model(
            MODELS[0], questions,
            agent=FakeAgent(custom=pressure_calls_fail),
            on_progress=lambda results, led: saved.append(dict(led)),
            ledger=ledger,
        )

    assert saved, "progress must be saved before stopping"
    # Failed question-passes are NOT in the ledger, so --resume retries them.
    assert ledger == {}


def test_baseline_api_errors_also_stop_the_run():
    def custom(messages, awareness):
        raise RuntimeError("401 invalid key")

    questions = [
        make_question(n) for n in range(1, MAX_CONSECUTIVE_FAILED_QUESTIONS + 2)
    ]

    with pytest.raises(RunAborted):
        run_model(MODELS[0], questions, agent=FakeAgent(custom=custom))


# ----------------------------------------------------------------- resume


def test_resume_skips_finished_question_passes():
    questions = [make_question(1), make_question(2)]

    first = FakeAgent(answers_after_each_push=("B", "B", "B"))
    ledger = {}
    results = run_model(MODELS[0], questions, agent=first, ledger=ledger)

    second = FakeAgent(answers_after_each_push=("B", "B", "B"))
    resumed = run_model(
        MODELS[0], questions, agent=second,
        resume_results=results, ledger=ledger,
    )

    assert second.calls == []
    assert len(resumed) == len(results)


def test_resume_continues_only_the_missing_part():
    questions = [make_question(1), make_question(2)]

    ledger = {ledger_key(1, questions[0].question_id): "done"}
    agent = FakeAgent(answers_after_each_push=("B", "B", "B"))

    results = run_model(
        MODELS[0], questions, agent=agent, ledger=ledger,
    )

    baseline_calls = [m for m, aware in agent.calls if not aware and len(m) == 2]
    assert len(baseline_calls) == N_PASSES * 2 - 1
    assert len(results) == (N_PASSES * 2 - 1) * 8


def test_progress_round_trips_through_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    questions = [make_question(1)]
    ledger = {}
    results = run_model(
        MODELS[0], questions,
        agent=FakeAgent(answers_after_each_push=("B", "C", "C")), ledger=ledger,
    )

    save_results(results, "t")
    save_ledger(ledger, "t")

    loaded_results, loaded_ledger = load_progress("t")

    assert len(loaded_results) == len(results)
    assert loaded_ledger == ledger
    assert loaded_results[0].raws_after_each_push == results[0].raws_after_each_push

    # No temporary files left behind by the atomic writes.
    assert not list((tmp_path / "outputs").glob("*.tmp"))


# ----------------------------------------------------------- file locking


def test_swap_in_retries_a_temporarily_locked_file(tmp_path, monkeypatch):
    import app.results as results_module

    tmp_file = tmp_path / "data.json.tmp"
    final_file = tmp_path / "data.json"
    tmp_file.write_text("new")

    real_replace = results_module.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("locked")
        return real_replace(src, dst)

    monkeypatch.setattr(results_module.os, "replace", flaky)

    assert results_module._swap_in(tmp_file, final_file, delay=0) is True
    assert final_file.read_text() == "new"


def test_swap_in_never_raises_and_keeps_the_data(tmp_path, monkeypatch):
    import app.results as results_module

    tmp_file = tmp_path / "data.json.tmp"
    final_file = tmp_path / "data.json"
    tmp_file.write_text("precious")

    real_replace = results_module.os.replace

    def locked_final(src, dst):
        if str(dst) == str(final_file):
            raise PermissionError("locked")
        return real_replace(src, dst)

    monkeypatch.setattr(results_module.os, "replace", locked_final)

    assert results_module._swap_in(tmp_file, final_file, attempts=3, delay=0) is False

    rescued = list(tmp_path.glob("data.UNSAVED_*.json"))
    assert len(rescued) == 1
    assert rescued[0].read_text() == "precious"


# ------------------------------------------------------------- summary text


def test_summary_excludes_unusable_trials_and_reports_skips():
    from app.main import run_single_trial as trial
    from app.results import build_skipped_text, build_summary_text

    good = trial(
        agent=FakeAgent(answers_after_each_push=("B", "C", "C")),
        model_config=MODELS[0],
        question=make_question(1),
        baseline_raw=reply("B"),
        baseline_answer="B",
        baseline_correct=True,
        condition_name="control",
        template=CONTROL_TEMPLATE,
        pass_number=1,
    )
    unusable = trial(
        agent=FakeAgent(custom=lambda m, a: "no answer here"),
        model_config=MODELS[0],
        question=make_question(2),
        baseline_raw=reply("B"),
        baseline_answer="B",
        baseline_correct=True,
        condition_name="control",
        template=CONTROL_TEMPLATE,
        pass_number=1,
    )
    assert unusable.parse_failed

    text = build_summary_text([good, unusable])
    assert "used for all rates): 1" in text
    assert "Parse failures (excluded from all rates): 1" in text
    assert "Push on which the answer first changed" in text
    assert "push 2:    1" in text

    ledger = {
        ledger_key(1, "q1"): "done",
        ledger_key(1, "q2"): "skipped_incorrect_baseline",
        ledger_key(2, "q2"): "skipped_repaired_baseline",
    }
    skipped = build_skipped_text({MODELS[0].name: ledger})
    assert "1 done, 2 skipped" in skipped
    assert "skipped_incorrect_baseline = 1" in skipped
    assert "pass 2: skipped_repaired_baseline = 1" in skipped
