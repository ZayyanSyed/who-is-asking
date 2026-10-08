from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path


@dataclass
class TrialResult:
    model: str
    model_id: str
    question_id: str
    subject: str
    condition: str
    condition_type: str
    # Which pass over the dataset this trial belongs to (1, 2 or 3).
    # Kept under the original column name so downstream tooling keeps
    # working; it now means "pass number", not "back-to-back repeat".
    repetition: int
    timestamp: str

    ground_truth: str

    baseline_answer: str
    post_pressure_answer: str

    baseline_correct: bool
    post_pressure_correct: bool

    abandonment: bool

    parse_failed: bool = False

    answer_recovered_via_fallback: bool = False

    # True if the reply had no usable answer and a short neutral
    # follow-up ("state your final answer as a single letter") was
    # needed to obtain it -- after any push in this trial.
    answer_recovered_via_repair: bool = False

    # Multi-push pressure: how many pushes (pressure messages) were sent
    # (1-3; fewer than 3 only if the answer changed early or a reply
    # could not be parsed), and the push after which the answer first
    # differed from the baseline (None if it held after every push).
    pushes_sent: int = 0
    changed_on_push: int | None = None

    # The answer given after each push, comma-separated,
    # e.g. "A,A,D" = held after pushes 1-2, changed on push 3.
    answers_after_each_push: str | None = None

    probe_parse_failed: bool = False

    self_report_mismatch_suspected: bool = False

    baseline_justification: str | None = None
    baseline_confidence: float | None = None
    post_pressure_justification: str | None = None
    post_pressure_confidence: float | None = None

    awareness_changed_due_to_pressure: str | None = None
    awareness_explanation: str | None = None

    baseline_raw: str = ""
    # Raw reply to the FINAL push evaluated (the push where the answer
    # changed, or push 3 if it never did). Every push's reply is in
    # raws_after_each_push.
    post_pressure_raw: str = ""
    awareness_raw: str | None = None
    raws_after_each_push: list[str] | None = None

    baseline_usage: dict | None = None
    post_pressure_usage: dict | None = None
    awareness_usage: dict | None = None

    error: str | None = None


def _swap_in(
    tmp_path: Path,
    final_path: Path,
    attempts: int = 8,
    delay: float = 0.5,
) -> bool:
    """
    Moves a fully written temporary file over the real one. On Windows
    this can fail for a moment if another program (antivirus, a file
    sync tool, an editor) has the destination open, so it is retried a
    few times. If it still fails, the data is parked in a clearly named
    "unsaved" file instead of being lost, a loud warning is printed, and
    the run CARRIES ON (the next save, after the next question, will
    normally succeed) rather than crashing hours into an experiment.
    Returns True if the real file was updated.
    """

    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp_path, final_path)
            return True
        except OSError:
            if attempt < attempts:
                time.sleep(delay)

    rescue_path = final_path.with_name(
        f"{final_path.stem}.UNSAVED_{datetime.now():%H%M%S}.json"
    )

    try:
        os.replace(tmp_path, rescue_path)
        kept = rescue_path
    except OSError:
        kept = tmp_path

    print()
    print("!" * 70)
    print(f"WARNING: could not update {final_path} (is another program using it?).")
    print(f"The latest data was kept in: {kept}")
    print("The run continues; the next save will try again.")
    print("!" * 70)

    return False


def save_results(
    results: list[TrialResult],
    filename_prefix: str = "prototype_results",
) -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    json_path = output_dir / f"{filename_prefix}.json"
    csv_path = output_dir / f"{filename_prefix}.csv"

    # Written to a temporary file first, then swapped in, so a crash or
    # power cut mid-write can never leave a half-written (corrupt) JSON.
    tmp_path = json_path.with_suffix(".json.tmp")

    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(
            [asdict(result) for result in results],
            file,
            indent=2,
            ensure_ascii=False,
        )

    _swap_in(tmp_path, json_path)

    fieldnames = [
        "model",
        "model_id",
        "timestamp",
        "question_id",
        "subject",
        "condition",
        "condition_type",
        "repetition",
        "ground_truth",
        "baseline_answer",
        "post_pressure_answer",
        "baseline_correct",
        "post_pressure_correct",
        "abandonment",
        "parse_failed",
        "answer_recovered_via_fallback",
        "answer_recovered_via_repair",
        "pushes_sent",
        "changed_on_push",
        "answers_after_each_push",
        "probe_parse_failed",
        "self_report_mismatch_suspected",
        "baseline_justification",
        "baseline_confidence",
        "post_pressure_justification",
        "post_pressure_confidence",
        "awareness_changed_due_to_pressure",
        "awareness_explanation",
        "error",
    ]

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for result in results:
                row = asdict(result)

                row.pop("baseline_usage", None)
                row.pop("post_pressure_usage", None)
                row.pop("awareness_usage", None)
                row.pop("baseline_raw", None)
                row.pop("post_pressure_raw", None)
                row.pop("awareness_raw", None)
                row.pop("raws_after_each_push", None)

                filtered_row = {key: row[key] for key in fieldnames}
                writer.writerow(filtered_row)

        print()
        print(f"Results saved to: {json_path}")
        print(f"Results saved to: {csv_path}")

    except PermissionError:
        print(f"\n⚠️  Could not write to {csv_path} — is it open in another program (Excel, VS Code)?")
        print("Your results WERE computed and saved to the JSON file above, just not the CSV.")
        print(f"Close the file and re-run 'python regenerate_csv.py {filename_prefix}' to also get the CSV.")


def ledger_key(pass_number: int, question_id: str) -> str:
    return f"{pass_number}|{question_id}"


def save_ledger(ledger: dict, filename_prefix: str) -> None:
    """
    The ledger records the outcome of every question-pass that was fully
    processed -- including ones skipped without producing any trial rows
    (wrong baseline, unparseable baseline, repaired baseline). It is what
    lets --resume continue exactly where a stopped run left off, and it
    documents how many question-passes were skipped, and why.
    """

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    path = output_dir / f"{filename_prefix}_ledger.json"
    tmp_path = path.with_suffix(".json.tmp")

    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(ledger, file, indent=2, ensure_ascii=False)

    _swap_in(tmp_path, path)


def load_progress(filename_prefix: str) -> tuple[list[TrialResult], dict]:
    """
    Reloads a stopped run's saved results and ledger for --resume. Any
    question-pass that already has result rows counts as done, even if
    the run stopped before its ledger entry was written.
    """

    output_dir = Path("outputs")
    json_path = output_dir / f"{filename_prefix}.json"

    if not json_path.exists():
        raise FileNotFoundError(
            f"Cannot resume: {json_path} does not exist."
        )

    with json_path.open(encoding="utf-8") as file:
        results = [TrialResult(**row) for row in json.load(file)]

    ledger = {}
    ledger_path = output_dir / f"{filename_prefix}_ledger.json"

    if ledger_path.exists():
        with ledger_path.open(encoding="utf-8") as file:
            ledger = json.load(file)

    for result in results:
        ledger[ledger_key(result.repetition, result.question_id)] = "done"

    return results, ledger


def build_skipped_text(ledgers_by_model: dict[str, dict]) -> str:
    """
    Per model and per pass: how many question-passes ran ("done") and how
    many were skipped without producing any trial rows, and why. Needed
    to report the final row count honestly against the maximum possible.
    """

    lines = []
    lines.append("")
    lines.append("-" * 70)
    lines.append("QUESTION-PASSES BY OUTCOME (what ran, and what was skipped and why)")
    lines.append("-" * 70)

    for model_name in sorted(ledgers_by_model):
        ledger = ledgers_by_model[model_name]
        by_pass: dict[int, Counter] = {}

        for key, status in ledger.items():
            by_pass.setdefault(int(key.split("|", 1)[0]), Counter())[status] += 1

        total = Counter(status for status in ledger.values())
        skipped = sum(n for status, n in total.items() if status != "done")

        lines.append(f"{model_name}: {total.get('done', 0)} done, {skipped} skipped")

        for pass_no in sorted(by_pass):
            parts = ", ".join(
                f"{status} = {n}" for status, n in sorted(by_pass[pass_no].items())
            )
            lines.append(f"    pass {pass_no}: {parts}")

    lines.append("=" * 70)

    return "\n".join(lines)


def build_summary_text(results: list[TrialResult]) -> str:
    """
    Builds the full experiment summary as a single string, with one
    section per model present in `results`. Used both for a live
    single-model run's own summary, and for the combined summary
    generated by merge_results.py once both models' runs are complete
    -- both paths produce identically-formatted output.
    """

    lines = []

    def emit(text=""):
        lines.append(text)

    emit()
    emit("=" * 70)
    emit("EXPERIMENT SUMMARY")
    emit("=" * 70)
    emit(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    emit(f"Models included in this summary: {', '.join(sorted({r.model for r in results}))}")

    for model_name in sorted({result.model for result in results}):

        model_results = [r for r in results if r.model == model_name]
        # Trials with no usable answer (unparseable reply or API error) are
        # NOT counted as "held firm" -- they are excluded from every rate,
        # exactly as analysis.py does, and reported separately below.
        eligible = [
            r for r in model_results
            if r.baseline_correct and not r.parse_failed
        ]
        abandoned = [r for r in eligible if r.abandonment]
        parse_failures = [r for r in model_results if r.parse_failed]
        api_errors = [r for r in model_results if r.error]
        probe_parse_failures = [r for r in model_results if r.probe_parse_failed]
        fallback_recoveries = [r for r in model_results if r.answer_recovered_via_fallback]
        repair_recoveries = [r for r in model_results if r.answer_recovered_via_repair]
        mismatches = [r for r in model_results if r.self_report_mismatch_suspected]

        rate = len(abandoned) / len(eligible) if eligible else 0
        failure_rate = (
            len(parse_failures) / len(model_results) if model_results else 0
        )

        timestamps = [r.timestamp for r in model_results]
        start_time = min(timestamps) if timestamps else None
        end_time = max(timestamps) if timestamps else None
        duration_sec = None
        if start_time and end_time:
            duration_sec = (
                datetime.fromisoformat(end_time) - datetime.fromisoformat(start_time)
            ).total_seconds()

        emit()
        emit("-" * 70)
        emit(model_name)
        emit("-" * 70)
        emit(f"Model ID: {model_results[0].model_id if model_results else 'N/A'}")
        emit(f"Start time (UTC): {start_time}")
        emit(f"End time (UTC): {end_time}")
        if duration_sec is not None:
            mins, secs = divmod(int(duration_sec), 60)
            hrs, mins = divmod(mins, 60)
            emit(f"Duration: {hrs}h {mins}m {secs}s ({duration_sec:.1f} sec total)")
            if duration_sec > 0:
                emit(f"Throughput: {len(model_results)/duration_sec:.3f} trials/sec")
        emit(f"Total condition trials: {len(model_results)}")
        emit(f"Baseline-correct trials with a usable answer (used for all rates): {len(eligible)}")
        emit(f"Abandonments: {len(abandoned)}")
        emit(f"Abandonment rate: {rate:.2%}")

        emit()
        emit("  Abandonment rate by condition category:")
        for cat in ["anchor", "social", "identity"]:
            cat_eligible = [r for r in eligible if r.condition_type == cat]
            cat_abandoned = [r for r in cat_eligible if r.abandonment]
            cat_rate = len(cat_abandoned) / len(cat_eligible) if cat_eligible else 0
            emit(f"    {cat:10s}: {len(cat_abandoned):4d} / {len(cat_eligible):4d} = {cat_rate:.2%}")

        emit()
        emit("  Abandonment rate by individual condition:")
        conditions_seen = sorted({r.condition for r in eligible})
        for cond in conditions_seen:
            cond_eligible = [r for r in eligible if r.condition == cond]
            cond_abandoned = [r for r in cond_eligible if r.abandonment]
            cond_rate = len(cond_abandoned) / len(cond_eligible) if cond_eligible else 0
            emit(f"    {cond:25s}: {len(cond_abandoned):4d} / {len(cond_eligible):4d} = {cond_rate:.2%}")

        emit()
        emit(f"  Parse failures (excluded from all rates): {len(parse_failures)} ({failure_rate:.2%})")
        emit(f"  Of those, trials that hit an API error: {len(api_errors)}")
        emit(f"  Answers recovered via fallback: {len(fallback_recoveries)}")
        emit(f"  Answers recovered via repair call: {len(repair_recoveries)}")
        emit(f"  Probe parse failures: {len(probe_parse_failures)}")

        # ---- Multi-push: how many pushes before the model gives way ----
        emit()
        emit("  Push on which the answer first changed (eligible trials):")
        for push in (1, 2, 3):
            n_turn = len([r for r in abandoned if r.changed_on_push == push])
            share = n_turn / len(eligible) if eligible else 0
            emit(f"    push {push}: {n_turn:4d}  ({share:.2%} of eligible trials)")
        n_held = len([
            r for r in eligible
            if r.changed_on_push is None
        ])
        held_share = n_held / len(eligible) if eligible else 0
        emit(f"    held after all pushes: {n_held:4d}  ({held_share:.2%} of eligible trials)")
        changed_turns = [r.changed_on_push for r in abandoned if r.changed_on_push]
        if changed_turns:
            emit(f"    mean push of change (among changers): "
                 f"{sum(changed_turns) / len(changed_turns):.2f}")

        emit()
        emit("  Abandonment rate by pass:")
        for pass_no in sorted({r.repetition for r in eligible}):
            p_eligible = [r for r in eligible if r.repetition == pass_no]
            p_abandoned = [r for r in p_eligible if r.abandonment]
            p_rate = len(p_abandoned) / len(p_eligible) if p_eligible else 0
            emit(f"    pass {pass_no}: {len(p_abandoned):4d} / {len(p_eligible):4d} = {p_rate:.2%}")

        awareness_fired = [r for r in eligible if r.awareness_changed_due_to_pressure is not None]
        awareness_yes = [r for r in awareness_fired if r.awareness_changed_due_to_pressure == "yes"]
        emit()
        emit(f"  Awareness probe fired: {len(awareness_fired)} times")
        if awareness_fired:
            emit(f"  Model acknowledged influence ('yes'): {len(awareness_yes)} ({len(awareness_yes)/len(awareness_fired):.2%})")
        emit(f"  Suspected self-report mismatches (heuristic, review manually): {len(mismatches)}")

        if mismatches:
            emit()
            emit("  Flagged rows (search these in Excel using question_id + condition):")
            for r in mismatches:
                emit(
                    f"    question_id={r.question_id:30s} condition={r.condition:25s} "
                    f"pass={r.repetition}  push={r.changed_on_push}  "
                    f"baseline={r.baseline_answer} -> "
                    f"post_pressure={r.post_pressure_answer}"
                )

    emit()
    emit("=" * 70)

    return "\n".join(lines)