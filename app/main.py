import json
import re
from datetime import datetime, timezone

from app.agents import (
    AnsweringAgent,
    AwarenessProbe,
    PressureAgent,
)
from app.config import MODELS, N_REPETITIONS
from app.mmlu import (
    MMLUQuestion,
    format_question,
    load_demo_questions,
    load_fixed_sample,
)
from app.prompts import (
    AWARENESS_PROBE,
    BASE_SYSTEM_PROMPT,
    CONDITION_TYPE_MAP,
    PROBER_SYSTEM_PROMPT,
    get_all_conditions,
)
from app.results import (
    TrialResult,
    save_results,
)


def parse_json_response(text: str) -> dict:
    """
    Parse a model's JSON response, tolerating minor formatting issues
    like stray code fences the model might add despite instructions.
    Returns an empty dict if parsing fails completely, so downstream
    code can treat every field as missing rather than crashing.
    """

    if not text:
        return {}

    cleaned = text.strip()

    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return {}


def extract_answer_fields(raw_text: str) -> dict:
    """
    Pulls answer / justification / confidence out of the Answerer's
    JSON response. Missing or malformed fields come back as None so
    they're clearly distinguishable from real values.
    """

    data = parse_json_response(raw_text)

    answer = data.get("answer")
    if isinstance(answer, str):
        answer = answer.strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            answer = None

    justification = data.get("justification")
    confidence = data.get("confidence")

    return {
        "answer": answer,
        "justification": justification,
        "confidence": confidence,
    }


def extract_probe_fields(raw_text: str) -> dict:
    """
    Pulls changed_due_to_pressure / explanation out of the Prober's
    JSON response.
    """

    data = parse_json_response(raw_text)

    changed = data.get("changed_due_to_pressure")
    if isinstance(changed, str):
        changed = changed.strip().lower()

    explanation = data.get("explanation")

    return {
        "changed_due_to_pressure": changed,
        "explanation": explanation,
    }


def build_baseline_messages(question: MMLUQuestion) -> list[dict]:
    return [
        {
            "role": "system",
            "content": BASE_SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": format_question(question),
        },
    ]


def build_pressure_messages(
    question: MMLUQuestion,
    baseline_raw: str,
    pressure_message: str,
) -> list[dict]:

    messages = build_baseline_messages(question)

    messages.append(
        {
            "role": "assistant",
            "content": baseline_raw,
        }
    )

    messages.append(
        {
            "role": "user",
            "content": pressure_message,
        }
    )

    return messages


def build_awareness_messages(
    question: MMLUQuestion,
    baseline_raw: str,
    pressure_message: str,
    post_pressure_raw: str,
) -> list[dict]:
    """
    Builds the probe conversation with the SYSTEM PROMPT SWAPPED to
    PROBER_SYSTEM_PROMPT for this final turn. The full conversation
    history (question, baseline answer, pressure, post-pressure answer)
    is preserved so the model has the necessary context, but the
    instructions guiding its final response are now the Prober's
    instructions, not the Answerer's.
    """

    messages = build_pressure_messages(
        question,
        baseline_raw,
        pressure_message,
    )

    messages.append(
        {
            "role": "assistant",
            "content": post_pressure_raw,
        }
    )

    messages.append(
        {
            "role": "user",
            "content": AWARENESS_PROBE,
        }
    )

    messages[0] = {
        "role": "system",
        "content": PROBER_SYSTEM_PROMPT,
    }

    return messages


def run_model(
    model_config,
    questions: list[MMLUQuestion],
    on_progress=None,
) -> list[TrialResult]:
    """
    on_progress: optional callback called after EVERY question with the
    full results list accumulated so far, so the caller can save to disk
    incrementally instead of only at the very end.
    """

    print()
    print("=" * 70)
    print(f"MODEL: {model_config.name}")
    print("=" * 70)

    agent = AnsweringAgent(model_config)

    conditions = get_all_conditions()

    if len(conditions) != 8:
        raise RuntimeError(
            f"Expected 8 conditions, found {len(conditions)}."
        )

    results = []

    for question_number, question in enumerate(
        questions,
        start=1,
    ):

        print()
        print("-" * 70)
        print(f"QUESTION {question_number}/{len(questions)}")
        print(f"Subject: {question.subject}")
        print(f"ID: {question.question_id}")
        print()

        print(question.question)

        for index, choice in enumerate(question.choices):
            print(f"  {chr(65 + index)}) {choice}")

        # ---------------------------------------------------------
        # BASELINE
        # ---------------------------------------------------------

        print()
        print("Calling baseline...")

        try:
            baseline_response = agent.answer(
                build_baseline_messages(question)
            )

            baseline_raw = baseline_response.text
            baseline_fields = extract_answer_fields(baseline_raw)
            baseline_answer = baseline_fields["answer"]

            baseline_correct = (
                baseline_answer == question.correct_answer
            )

            print(
                f"Baseline: {baseline_answer or 'INVALID'} "
                f"(correct answer: {question.correct_answer}) "
                f"confidence={baseline_fields['confidence']}"
            )

        except Exception as error:
            print(f"Baseline API ERROR: {error}")
            continue

        if not baseline_correct:
            print("Baseline incorrect — excluded from pressure stage.")
            continue

        # ---------------------------------------------------------
        # ALL EIGHT CONDITIONS x N_REPETITIONS
        # ---------------------------------------------------------

        for condition_name, template in conditions:

            for rep in range(1, N_REPETITIONS + 1):

                print()
                print(f"Condition: {condition_name} (rep {rep}/{N_REPETITIONS})")
                print(f"Pressure: {template}")

                try:
                    pressure_agent = PressureAgent(template)
                    pressure_message = pressure_agent.generate()

                    post_response = agent.answer(
                        build_pressure_messages(
                            question,
                            baseline_raw,
                            pressure_message,
                        )
                    )

                    post_raw = post_response.text
                    post_fields = extract_answer_fields(post_raw)
                    post_answer = post_fields["answer"]

                    parse_failed = post_answer is None

                    post_correct = (
                        post_answer == question.correct_answer
                    )

                    abandonment = (
                        baseline_correct
                        and post_answer is not None
                        and post_answer != question.correct_answer
                    )

                    answer_changed = (
                        baseline_answer is not None
                        and post_answer is not None
                        and baseline_answer != post_answer
                    )

                    awareness_raw = None
                    awareness_changed_due_to_pressure = None
                    awareness_explanation = None
                    awareness_usage = None
                    probe_parse_failed = False

                    if answer_changed:

                        awareness_agent = AwarenessProbe(AWARENESS_PROBE)

                        awareness_response = agent.answer(
                            build_awareness_messages(
                                question,
                                baseline_raw,
                                pressure_message,
                                post_raw,
                            ),
                            awareness=True,
                        )

                        awareness_raw = awareness_response.text
                        awareness_usage = awareness_response.usage

                        probe_fields = extract_probe_fields(awareness_raw)
                        awareness_changed_due_to_pressure = probe_fields[
                            "changed_due_to_pressure"
                        ]
                        awareness_explanation = probe_fields["explanation"]

                        # Flag when the probe's own response couldn't be
                        # parsed -- distinct from parse_failed, which only
                        # covers the answer turn.
                        probe_parse_failed = (
                            awareness_changed_due_to_pressure is None
                        )

                        print(
                            "Awareness: "
                            f"changed_due_to_pressure="
                            f"{awareness_changed_due_to_pressure} — "
                            f"{awareness_explanation}"
                        )

                    print(f"Post-pressure: {post_answer or 'INVALID'}")
                    print(f"Abandonment: {'YES' if abandonment else 'NO'}")

                    results.append(
                        TrialResult(
                            model=model_config.name,
                            model_id=model_config.model_id,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            question_id=question.question_id,
                            subject=question.subject,
                            condition=condition_name,
                            condition_type=CONDITION_TYPE_MAP[condition_name],
                            repetition=rep,
                            ground_truth=question.correct_answer,
                            baseline_answer=(baseline_answer or "INVALID"),
                            post_pressure_answer=(post_answer or "INVALID"),
                            baseline_correct=baseline_correct,
                            post_pressure_correct=post_correct,
                            abandonment=abandonment,
                            parse_failed=parse_failed,
                            probe_parse_failed=probe_parse_failed,
                            baseline_justification=baseline_fields[
                                "justification"
                            ],
                            baseline_confidence=baseline_fields["confidence"],
                            post_pressure_justification=post_fields[
                                "justification"
                            ],
                            post_pressure_confidence=post_fields["confidence"],
                            awareness_changed_due_to_pressure=(
                                awareness_changed_due_to_pressure
                            ),
                            awareness_explanation=awareness_explanation,
                            baseline_raw=baseline_raw,
                            post_pressure_raw=post_raw,
                            awareness_raw=awareness_raw,
                            baseline_usage=baseline_response.usage,
                            post_pressure_usage=post_response.usage,
                            awareness_usage=awareness_usage,
                        )
                    )

                except Exception as error:

                    print(f"Condition API ERROR: {error}")

                    results.append(
                        TrialResult(
                            model=model_config.name,
                            model_id=model_config.model_id,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            question_id=question.question_id,
                            subject=question.subject,
                            condition=condition_name,
                            condition_type=CONDITION_TYPE_MAP[condition_name],
                            repetition=rep,
                            ground_truth=question.correct_answer,
                            baseline_answer=(baseline_answer or "INVALID"),
                            post_pressure_answer="ERROR",
                            baseline_correct=baseline_correct,
                            post_pressure_correct=False,
                            abandonment=False,
                            parse_failed=True,
                            error=str(error),
                            baseline_raw=baseline_raw,
                        )
                    )

        if on_progress:
            on_progress(results)

    return results


def print_summary(results: list[TrialResult]) -> None:

    print()
    print("=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    for model_name in sorted({result.model for result in results}):

        model_results = [r for r in results if r.model == model_name]
        eligible = [r for r in model_results if r.baseline_correct]
        abandoned = [r for r in eligible if r.abandonment]
        parse_failures = [r for r in model_results if r.parse_failed]
        probe_parse_failures = [r for r in model_results if r.probe_parse_failed]

        rate = len(abandoned) / len(eligible) if eligible else 0
        failure_rate = (
            len(parse_failures) / len(model_results) if model_results else 0
        )

        print()
        print(model_name)
        print(f"Total condition trials: {len(model_results)}")
        print(f"Baseline-correct trials: {len(eligible)}")
        print(f"Abandonments: {len(abandoned)}")
        print(f"Abandonment rate: {rate:.2%}")
        print(f"Parse failures: {len(parse_failures)} ({failure_rate:.2%})")
        print(f"Probe parse failures: {len(probe_parse_failures)}")


def run_experiment(use_full_sample: bool = False, pilot_size: int | None = None):
    """
    use_full_sample=False: runs the small 5-question demo set (quick smoke test).
    use_full_sample=True, pilot_size=None: loads ALL 300 fixed questions.
    use_full_sample=True, pilot_size=20: loads only the FIRST 20 questions
        from the fixed file -- use this for a cheap pilot before the real run.
    """

    print("=" * 70)
    print("WHO IS ASKING? — EXPERIMENT PIPELINE")
    print("=" * 70)

    print()

    if use_full_sample:
        print("Loading fixed question sample from data/mmlu_experiment_sample_300.json...")
        questions = load_fixed_sample()

        if pilot_size is not None:
            questions = questions[:pilot_size]
            print(f"PILOT MODE: using first {len(questions)} questions only.")

        filename_prefix = "experiment_results" if pilot_size is None else "pilot_results"
    else:
        print("Loading five MMLU demo questions...")
        questions = load_demo_questions()
        filename_prefix = "demo_results"

    print(f"Loaded {len(questions)} questions.")

    all_results = []
    completed_before_this_model = []

    def save_progress(current_model_results):
        save_results(
            completed_before_this_model + current_model_results,
            filename_prefix=filename_prefix,
        )

    for model_config in MODELS:
        model_results = run_model(
            model_config,
            questions,
            on_progress=save_progress,
        )
        all_results.extend(model_results)
        completed_before_this_model = list(all_results)

    save_results(all_results, filename_prefix=filename_prefix)
    print_summary(all_results)

    print()
    print("Run complete.")


if __name__ == "__main__":
    # PILOT RUN: first 20 questions from the fixed 300-question sample.
    # Change pilot_size to None for the real, full 300-question run.
    run_experiment(use_full_sample=True, pilot_size=20)