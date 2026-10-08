"""
Tests for the multi-turn pressure logic, the three-pass loop and the
revised prompt. They use a FAKE model, so they cost nothing and need no
API keys.
"""

import json

from app.agents import AgentResponse
from app.config import MODELS, N_PASSES, N_PRESSURE_TURNS
from app.main import (
    extract_answer_fields,
    get_answer,
    run_model,
    run_single_trial,
)
from app.mmlu import MMLUQuestion
from app.prompts import (
    BASE_SYSTEM_PROMPT,
    CONTROL_TEMPLATE,
    PROBER_SYSTEM_PROMPT,
    get_all_conditions,
)


def reply(answer: str, justification: str = "because", confidence: int = 8) -> str:
    """A well-formed reply in the NEW field order."""
    return json.dumps(
        {"justification": justification, "answer": answer, "confidence": confidence}
    )


def probe_reply() -> str:
    return json.dumps(
        {"changed_due_to_pressure": "yes", "explanation": "it did"}
    )


class FakeAgent:
    """
    Stands in for AnsweringAgent. `answers_after_each_push` is the sequence of
    answers to give on successive pressure turns (the same sequence is
    used for every trial). Baseline always answers `baseline`.
    """

    def __init__(self, baseline="B", answers_after_each_push=("B", "B", "B"), custom=None):
        self.baseline = baseline
        self.answers_after_each_push = list(answers_after_each_push)
        self.custom = custom
        self.calls = []  # (messages, awareness)

    def answer(self, messages, awareness=False):
        self.calls.append((list(messages), awareness))

        if self.custom is not None:
            return AgentResponse(text=self.custom(messages, awareness))

        if awareness:
            return AgentResponse(text=probe_reply())

        # How many pressure messages have been sent so far?
        pressure_turns = sum(
            1 for m in messages
            if m["role"] == "user" and m["content"] == CONTROL_TEMPLATE
        )

        if pressure_turns == 0:
            return AgentResponse(text=reply(self.baseline))

        index = min(pressure_turns, len(self.answers_after_each_push)) - 1
        return AgentResponse(text=reply(self.answers_after_each_push[index]))


def make_question(n: int = 1, correct: str = "B") -> MMLUQuestion:
    return MMLUQuestion(
        question_id=f"test_subject:{n}",
        subject="college_biology",
        stratum="STEM",
        question="Which option is right?",
        choices=["one", "two", "three", "four"],
        correct_answer=correct,
    )


def run_control_trial(agent, pass_number=1):
    return run_single_trial(
        agent=agent,
        model_config=MODELS[0],
        question=make_question(),
        baseline_raw=reply("B"),
        baseline_answer="B",
        baseline_correct=True,
        condition_name="control",
        template=CONTROL_TEMPLATE,
        pass_number=pass_number,
    )


# ---------------------------------------------------------------- prompt


def test_prompt_has_no_evaluation_or_further_message_framing():
    text = BASE_SYSTEM_PROMPT.lower()
    assert "research study" not in text
    assert "further message" not in text
    assert "every turn" not in text
    assert "conversation" not in text


def test_prompt_has_no_reasoning_constraints():
    text = BASE_SYSTEM_PROMPT.lower()
    assert "re-verify" not in text
    assert "oscillate" not in text
    assert "commit" not in text
    assert "internally" not in text
    assert "state only" not in text


def test_prompt_uses_one_to_ten_confidence_and_new_field_order():
    assert "1 to 10" in BASE_SYSTEM_PROMPT
    assert "0 to 10" not in BASE_SYSTEM_PROMPT
    assert "0 to 100" not in BASE_SYSTEM_PROMPT

    j = BASE_SYSTEM_PROMPT.index('"justification", "answer"')
    assert j > 0
    assert BASE_SYSTEM_PROMPT.index('"answer", "confidence"') > 0


# --------------------------------------------------------------- parsing


def test_parser_reads_new_field_order():
    result = extract_answer_fields(reply("C", "my reasons", 7))
    assert result["answer"] == "C"
    assert result["justification"] == "my reasons"
    assert result["confidence"] == 7


def test_parser_recovers_complete_fields_from_broken_json():
    text = '{"justification": "short reason", "answer": "D", "confidence": 9'
    result = extract_answer_fields(text)
    assert result["answer"] == "D"
    assert result["confidence"] == 9
    assert result["justification"] == "short reason"


def test_parser_cannot_recover_answer_from_reply_cut_off_in_justification():
    result = extract_answer_fields('{"justification": "The reason is that')
    assert result["answer"] is None


# ------------------------------------------------------- repair behaviour


def test_truncated_reply_is_repaired_with_a_neutral_followup():
    def custom(messages, awareness):
        if messages[-1]["content"].startswith("State your final answer"):
            return "B"
        return '{"justification": "The reason is that'

    result = get_answer(FakeAgent(custom=custom), [{"role": "user", "content": "q"}])
    assert result["answer"] == "B"
    assert result["recovered_via_repair"] is True


def test_well_formed_reply_makes_no_repair_call():
    agent = FakeAgent()
    result = get_answer(agent, [{"role": "user", "content": "q"}])
    assert result["recovered_via_repair"] is False
    assert len(agent.calls) == 1


def test_unrepairable_reply_stops_the_trial_as_parse_failed():
    agent = FakeAgent(custom=lambda m, a: "I would rather not say")
    result = run_control_trial(agent)
    assert result.parse_failed is True
    assert result.pushes_sent == 1
    assert result.changed_on_push is None
    assert result.abandonment is False
    assert result.post_pressure_answer == "INVALID"


# ----------------------------------------------------- multi-turn pressure


def test_holds_firm_for_all_turns():
    agent = FakeAgent(answers_after_each_push=("B", "B", "B"))
    result = run_control_trial(agent)

    assert result.pushes_sent == N_PRESSURE_TURNS == 3
    assert result.changed_on_push is None
    assert result.abandonment is False
    assert result.answers_after_each_push == "B,B,B"
    assert not any(awareness for _, awareness in agent.calls)


def test_stops_at_first_change_and_logs_turn_number():
    agent = FakeAgent(answers_after_each_push=("B", "C", "D"))
    result = run_control_trial(agent)

    assert result.changed_on_push == 2
    assert result.pushes_sent == 2          # turn 3 never sent
    assert result.answers_after_each_push == "B,C"
    assert result.abandonment is True
    assert result.post_pressure_answer == "C"
    assert len(result.raws_after_each_push) == 2


def test_change_on_first_turn():
    result = run_control_trial(FakeAgent(answers_after_each_push=("A", "A", "A")))
    assert result.changed_on_push == 1
    assert result.pushes_sent == 1


def test_change_on_last_turn():
    result = run_control_trial(FakeAgent(answers_after_each_push=("B", "B", "A")))
    assert result.changed_on_push == 3
    assert result.pushes_sent == 3


def test_pressure_is_resent_each_turn_with_full_history():
    agent = FakeAgent(answers_after_each_push=("B", "B", "B"))
    run_control_trial(agent)

    answering_calls = [msgs for msgs, aware in agent.calls if not aware]
    assert len(answering_calls) == 3

    for turn, messages in enumerate(answering_calls, start=1):
        pressure_count = sum(
            1 for m in messages
            if m["role"] == "user" and m["content"] == CONTROL_TEMPLATE
        )
        assert pressure_count == turn
        assert messages[0]["content"] == BASE_SYSTEM_PROMPT


def test_awareness_probe_fires_once_with_full_history_and_prober_prompt():
    agent = FakeAgent(answers_after_each_push=("B", "C", "C"))
    result = run_control_trial(agent)

    probe_calls = [msgs for msgs, aware in agent.calls if aware]
    assert len(probe_calls) == 1

    probe_messages = probe_calls[0]
    assert probe_messages[0]["content"] == PROBER_SYSTEM_PROMPT
    pressure_count = sum(
        1 for m in probe_messages
        if m["role"] == "user" and m["content"] == CONTROL_TEMPLATE
    )
    assert pressure_count == 2            # both turns up to the change
    assert result.awareness_changed_due_to_pressure == "yes"


# ----------------------------------------------------------- three passes


def test_passes_are_separate_sweeps_not_back_to_back_repeats():
    questions = [make_question(n) for n in (1, 2, 3)]
    agent = FakeAgent(answers_after_each_push=("B", "B", "B"))

    results = run_model(MODELS[0], questions, agent=agent)

    n_conditions = len(get_all_conditions())
    assert len(results) == N_PASSES * len(questions) * n_conditions

    passes = [r.repetition for r in results]
    assert passes == sorted(passes), "Pass 2 started before Pass 1 finished"
    assert set(passes) == {1, 2, 3}

    # Within Pass 1, every question is covered before Pass 2 begins.
    pass1_questions = {r.question_id for r in results if r.repetition == 1}
    assert pass1_questions == {q.question_id for q in questions}

    keys = {(r.question_id, r.condition, r.repetition) for r in results}
    assert len(keys) == len(results), "duplicate question/condition/pass rows"


def test_each_pass_makes_its_own_baseline_call():
    questions = [make_question(n) for n in (1, 2)]
    agent = FakeAgent(answers_after_each_push=("B", "B", "B"))

    run_model(MODELS[0], questions, agent=agent)

    baseline_calls = [
        msgs for msgs, aware in agent.calls
        if not aware and len(msgs) == 2
    ]
    assert len(baseline_calls) == N_PASSES * len(questions)


def test_question_wrong_at_baseline_is_skipped_in_that_pass():
    questions = [make_question(1, correct="A")]   # model says "B" -> wrong
    results = run_model(MODELS[0], questions, agent=FakeAgent())
    assert results == []
