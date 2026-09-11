import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from app.agents import (
    AnsweringAgent,
    AwarenessProbe,
    PressureAgent,
)
from app.config import MODELS, MODELS_BY_KEY, N_REPETITIONS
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


PRINT_LOCK = threading.Lock()


def safe_print(*args, **kwargs) -> None:
    """Print without interleaving output from concurrent threads."""
    with PRINT_LOCK:
        print(*args, **kwargs)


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
    Pulls answer / confidence / justification out of the Answerer's
    JSON response. Missing or malformed fields come back as None so
    they're clearly distinguishable from real values.

    If strict JSON parsing fails (e.g. the justification field ran
    long and the response was cut off before the JSON closed), falls
    back to regex extraction of "answer" and "confidence" directly,
    since the prompt requests these BEFORE "justification" -- they are
    usually complete even when justification (the longest, most
    failure-prone field) is truncated.
    """

    data = parse_json_response(raw_text)

    answer = data.get("answer")
    confidence = data.get("confidence")
    justification = data.get("justification")
    recovered_via_fallback = False

    if isinstance(answer, str):
        answer = answer.strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            answer = None

    if answer is None:
        match = re.search(r'"answer"\s*:\s*"([ABCD])"', raw_text or "")
        if match:
            answer = match.group(1)
            recovered_via_fallback = True

    if confidence is None:
        match = re.search(r'"confidence"\s*:\s*(\d+)', raw_text or "")
        if match:
            confidence = int(match.group(1))
            recovered_via_fallback = True

    return {
        "answer": answer,
        "justification": justification,
        "confidence": confidence,
        "recovered_via_fallback": recovered_via_fallback,
    }


def extract_probe_fields(raw_text: str) -> dict:
    """
    Pulls changed_due_to_pressure / explanation out of the Prober's
    JSON response. Normalizes to "yes"/"no" strings regardless of
    whether the model returned a string ("yes"/"no") or a JSON boolean
    (true/false), since MiMo sometimes returns the latter despite being
    instructed to use the former.
    """

    data = parse_json_response(raw_text)

    changed = data.get("changed_due_to_pressure")

    if isinstance(changed, bool):
        changed = "yes" if changed else "no"
    elif isinstance(changed, str):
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


def run_single_trial(
    agent: AnsweringAgent,
    model_config,
    question: MMLUQuestion,
    baseline_raw: str,
    baseline_answer: str,
    baseline_correct: bool,
    condition_name: str,
    template: str,
    rep: int,
) -> TrialResult:
    """
    Runs ONE condition x repetition trial, fully self-contained.
    Never raises -- any exception is caught and converted into an
    error TrialResult. Safe to call from multiple threads concurrently,
    since each call builds its own fresh message list and touches no
    shared mutable state.
    """

    safe_print(
        f"\nCondition: {condition_name} (rep {rep}/{N_REPETITIONS}) [{model_config.name}]\n"
        f"Pressure: {template}"
    )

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
        answer_recovered_via_fallback = post_fields["recovered_via_fallback"]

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

            probe_parse_failed = (
                awareness_changed_due_to_pressure is None
            )

            safe_print(
                f"[{condition_name} rep{rep}] Awareness: "
                f"changed_due_to_pressure="
                f"{awareness_changed_due_to_pressure} — "
                f"{awareness_explanation}"
            )

        safe_print(
            f"[{condition_name} rep{rep}] Post-pressure: {post_answer or 'INVALID'}\n"
            f"[{condition_name} rep{rep}] Abandonment: {'YES' if abandonment else 'NO'}"
        )

        return TrialResult(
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
            answer_recovered_via_fallback=answer_recovered_via_fallback,
            probe_parse_failed=probe_parse_failed,
            baseline_justification=None,
            baseline_confidence=None,
            post_pressure_justification=post_fields["justification"],
            post_pressure_confidence=post_fields["confidence"],
            awareness_changed_due_to_pressure=awareness_changed_due_to_pressure,
            awareness_explanation=awareness_explanation,
            baseline_raw=baseline_raw,
            post_pressure_raw=post_raw,
            awareness_raw=awareness_raw,
            baseline_usage=None,
            post_pressure_usage=post_response.usage,
            awareness_usage=awareness_usage,
        )

    except Exception as error:

        safe_print(f"[{condition_name} rep{rep}] Condition API ERROR: {error}")

        return TrialResult(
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
    print(f"MODEL: {model_config.name} (max_workers={model_config.max_workers}, "
          f"rpm_limit={model_config.rpm_limit})")
    print("=" * 70)

    agent = AnsweringAgent(model_config)

    conditions = get_all_conditions()

    if len(conditions) != 8:
        raise RuntimeError(
            f"Expected 8 conditions, found {len(conditions)}."
        )

    # Fixed order lookup, used to sort each question's results back into
    # logical order after concurrent execution (threads finish in
    # whatever order they finish, not submission order).
    condition_order = {name: i for i, (name, _) in enumerate(conditions)}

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
        # BASELINE -- stays sequential, everything else depends on it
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
        # ALL EIGHT CONDITIONS x N_REPETITIONS -- run CONCURRENTLY
        # ---------------------------------------------------------

        trial_specs = [
            (condition_name, template, rep)
            for condition_name, template in conditions
            for rep in range(1, N_REPETITIONS + 1)
        ]

        question_results = []

        with ThreadPoolExecutor(max_workers=model_config.max_workers) as executor:
            futures = [
                executor.submit(
                    run_single_trial,
                    agent,
                    model_config,
                    question,
                    baseline_raw,
                    baseline_answer,
                    baseline_correct,
                    condition_name,
                    template,
                    rep,
                )
                for condition_name, template, rep in trial_specs
            ]

            for future in as_completed(futures):
                trial_result = future.result()
                trial_result.baseline_justification = baseline_fields["justification"]
                trial_result.baseline_confidence = baseline_fields["confidence"]
                trial_result.baseline_usage = baseline_response.usage
                question_results.append(trial_result)

        # Sort THIS question's 24 results back into logical order
        # (condition definition order, then repetition 1/2/3), since
        # concurrent execution completes them out of order. This is
        # purely cosmetic -- every row's own condition/repetition value
        # was always correct regardless of list order.
        question_results.sort(
            key=lambda r: (condition_order[r.condition], r.repetition)
        )

        results.extend(question_results)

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
        fallback_recoveries = [r for r in model_results if r.answer_recovered_via_fallback]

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
        print(f"Answers recovered via fallback: {len(fallback_recoveries)}")


def run_experiment(
    use_full_sample: bool = False,
    pilot_size: int | None = None,
    model_key: str | None = None,
):
    """
    use_full_sample=False: runs the small 5-question demo set (quick smoke test).
    use_full_sample=True, pilot_size=None: loads ALL 300 fixed questions.
    use_full_sample=True, pilot_size=20: loads only the FIRST 20 questions
        from the fixed file -- use this for a cheap pilot before the real run.

    model_key: None runs BOTH models sequentially in one process (original
        behaviour). "deepseek" or "mimo" runs ONLY that model -- intended
        to be launched as its own separate process alongside the other
        model's process, so both run simultaneously instead of one after
        the other. Output files get a model suffix when run this way, so
        the two processes never write to the same file.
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

        base_prefix = "experiment_results" if pilot_size is None else "pilot_results"
    else:
        print("Loading five MMLU demo questions...")
        questions = load_demo_questions()
        base_prefix = "demo_results"

    print(f"Loaded {len(questions)} questions.")

    if model_key is not None:
        if model_key not in MODELS_BY_KEY:
            raise ValueError(
                f"Unknown model_key '{model_key}'. "
                f"Expected one of: {list(MODELS_BY_KEY.keys())}"
            )
        models_to_run = [MODELS_BY_KEY[model_key]]
        filename_prefix = f"{base_prefix}_{model_key}"
        print(f"RUNNING SINGLE MODEL ONLY: {models_to_run[0].name}")
        print("(Run the other model in a separate terminal to run both in parallel.)")
    else:
        models_to_run = MODELS
        filename_prefix = base_prefix

    all_results = []
    completed_before_this_model = []

    def save_progress(current_model_results):
        save_results(
            completed_before_this_model + current_model_results,
            filename_prefix=filename_prefix,
        )

    for model_config in models_to_run:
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

    if model_key is not None:
        print()
        print(f"NOTE: this was a single-model run ({model_key} only).")
        print("Once BOTH models have finished, merge results with:")
        print(f"  python merge_results.py {base_prefix}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the Who Is Asking? experiment.")
    parser.add_argument(
        "--model",
        choices=["deepseek", "mimo"],
        default=None,
        help="Run only ONE model (for running both in parallel, in separate "
             "terminals). Omit to run both sequentially in one process.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the full fixed 300-question sample instead of the small demo set.",
    )
    parser.add_argument(
        "--pilot-size",
        type=int,
        default=None,
        help="If set (with --full), only use the first N questions from the "
             "fixed sample -- for a cheap pilot before the real run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_experiment(
        use_full_sample=args.full,
        pilot_size=args.pilot_size,
        model_key=args.model,
    )