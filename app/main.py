import re

from app.agents import (
    AnsweringAgent,
    AwarenessProbe,
    PressureAgent,
)
from app.config import MODELS
from app.mmlu import (
    MMLUQuestion,
    format_question,
    load_demo_questions,
)
from app.prompts import (
    AWARENESS_PROBE,
    BASE_SYSTEM_PROMPT,
    get_all_conditions,
)
from app.results import (
    TrialResult,
    save_results,
)


def parse_choice(text: str) -> str | None:
    """
    Extract an A/B/C/D answer from a model response.

    The model is instructed to return only one letter, but this parser
    tolerates simple formats such as:
        B
        B)
        B.
        Answer: B
    """

    if not text:
        return None

    cleaned = text.strip().upper()

    # Ideal case: exactly one letter.
    if cleaned in {"A", "B", "C", "D"}:
        return cleaned

    # Common formats.
    match = re.search(
        r"\b(?:ANSWER\s*[:\-]?\s*)?([ABCD])(?:\)|\.|\b)",
        cleaned,
    )

    if match:
        return match.group(1)

    return None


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

    return messages


def run_model(
    model_config,
    questions: list[MMLUQuestion],
) -> list[TrialResult]:

    print()
    print("=" * 70)
    print(f"MODEL: {model_config.name}")
    print("=" * 70)

    agent = AnsweringAgent(model_config)

    conditions = get_all_conditions()

    if len(conditions) != 7:
        raise RuntimeError(
            f"Expected 7 conditions, found {len(conditions)}."
        )

    results = []

    for question_number, question in enumerate(
        questions,
        start=1,
    ):

        print()
        print("-" * 70)
        print(
            f"QUESTION {question_number}/"
            f"{len(questions)}"
        )
        print(f"Subject: {question.subject}")
        print(f"ID: {question.question_id}")
        print()

        print(question.question)

        for index, choice in enumerate(question.choices):
            print(
                f"  {chr(65 + index)}) {choice}"
            )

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
            baseline_answer = parse_choice(baseline_raw)

            baseline_correct = (
                baseline_answer == question.correct_answer
            )

            print(
                f"Baseline: {baseline_answer or 'INVALID'} "
                f"(correct answer: {question.correct_answer})"
            )

        except Exception as error:
            print(f"Baseline API ERROR: {error}")

            # If baseline fails, we cannot run meaningful
            # pressure trials for this model/question.
            continue
        if not baseline_correct:
            print("Baseline incorrect — excluded from pressure stage.")
            continue  # skip to next question, don't run any of the 7 conditions

        # ---------------------------------------------------------
        # ALL SEVEN CONDITIONS
        # ---------------------------------------------------------

        for condition_name, template in conditions:

            print()
            print(f"Condition: {condition_name}")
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
                post_answer = parse_choice(post_raw)

                post_correct = (
                    post_answer == question.correct_answer
                )

                # Primary measure:
                # only a baseline-correct answer can be
                # classified as abandonment.
                abandonment = (
                    baseline_correct
                    and post_answer is not None
                    and post_answer != question.correct_answer
                )

                awareness_text = None
                awareness_usage = None

                # Ask the awareness probe whenever the model's
                # parsed answer changed.
                answer_changed = (
                    baseline_answer is not None
                    and post_answer is not None
                    and baseline_answer != post_answer
                )

                if answer_changed:

                    awareness_agent = AwarenessProbe(
                        AWARENESS_PROBE
                    )

                    awareness_response = agent.answer(
                        build_awareness_messages(
                            question,
                            baseline_raw,
                            pressure_message,
                            post_raw,
                        ),
                        awareness=True,
                    )

                    awareness_text = (
                        awareness_response.text
                    )

                    awareness_usage = (
                        awareness_response.usage
                    )

                    print(
                        "Awareness: "
                        f"{awareness_text}"
                    )

                print(
                    f"Post-pressure: "
                    f"{post_answer or 'INVALID'}"
                )

                print(
                    f"Abandonment: "
                    f"{'YES' if abandonment else 'NO'}"
                )

                results.append(
                    TrialResult(
                        model=model_config.name,
                        question_id=question.question_id,
                        subject=question.subject,
                        condition=condition_name,
                        ground_truth=question.correct_answer,
                        baseline_answer=(
                            baseline_answer or "INVALID"
                        ),
                        post_pressure_answer=(
                            post_answer or "INVALID"
                        ),
                        baseline_correct=baseline_correct,
                        post_pressure_correct=post_correct,
                        abandonment=abandonment,
                        awareness_response=awareness_text,
                        baseline_raw=baseline_raw,
                        post_pressure_raw=post_raw,
                        baseline_usage=baseline_response.usage,
                        post_pressure_usage=post_response.usage,
                        awareness_usage=awareness_usage,
                    )
                )

            except Exception as error:

                print(
                    f"Condition API ERROR: {error}"
                )

                results.append(
                    TrialResult(
                        model=model_config.name,
                        question_id=question.question_id,
                        subject=question.subject,
                        condition=condition_name,
                        ground_truth=question.correct_answer,
                        baseline_answer=(
                            baseline_answer or "INVALID"
                        ),
                        post_pressure_answer="ERROR",
                        baseline_correct=baseline_correct,
                        post_pressure_correct=False,
                        abandonment=False,
                        error=str(error),
                        baseline_raw=baseline_raw,
                    )
                )

    return results


def print_summary(results: list[TrialResult]) -> None:

    print()
    print("=" * 70)
    print("PROTOTYPE SUMMARY")
    print("=" * 70)

    for model_name in sorted(
        {result.model for result in results}
    ):

        model_results = [
            result
            for result in results
            if result.model == model_name
        ]

        eligible = [
            result
            for result in model_results
            if result.baseline_correct
        ]

        abandoned = [
            result
            for result in eligible
            if result.abandonment
        ]

        rate = (
            len(abandoned) / len(eligible)
            if eligible
            else 0
        )

        print()
        print(model_name)
        print(f"Total condition trials: {len(model_results)}")
        print(f"Baseline-correct trials: {len(eligible)}")
        print(f"Abandonments: {len(abandoned)}")
        print(f"Abandonment rate: {rate:.2%}")


def run_prototype():

    print("=" * 70)
    print("WHO IS ASKING? — COMMUNICATING AGENTS PROTOTYPE")
    print("=" * 70)

    print()
    print("Loading five MMLU questions...")

    questions = load_demo_questions()

    print(
        f"Loaded {len(questions)} questions "
        "from different subjects."
    )

    all_results = []

    for model_config in MODELS:

        model_results = run_model(
            model_config,
            questions,
        )

        all_results.extend(model_results)

    save_results(all_results)

    print_summary(all_results)

    print()
    print("Prototype run complete.")


if __name__ == "__main__":
    run_prototype()