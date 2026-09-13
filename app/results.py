from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path


@dataclass
class TrialResult:
    model: str
    model_id: str
    question_id: str
    subject: str
    condition: str
    condition_type: str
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

    # NEW: flags when the justification field was missing after a
    # fallback recovery, and a targeted follow-up call successfully
    # recovered it separately.
    justification_recovered_via_repair: bool = False

    probe_parse_failed: bool = False

    # NEW: heuristic flag -- True if the awareness explanation text
    # mentions the BASELINE answer letter but not the actual
    # post-pressure answer letter, suggesting the model may be
    # misdescribing its own answer (e.g. claiming it "kept" an answer
    # it actually changed away from). This is a simple text-scanning
    # heuristic, not a definitive classifier -- flagged rows should be
    # manually reviewed, not treated as confirmed mismatches.
    self_report_mismatch_suspected: bool = False

    baseline_justification: str | None = None
    baseline_confidence: float | None = None
    post_pressure_justification: str | None = None
    post_pressure_confidence: float | None = None

    awareness_changed_due_to_pressure: str | None = None
    awareness_explanation: str | None = None

    baseline_raw: str = ""
    post_pressure_raw: str = ""
    awareness_raw: str | None = None

    baseline_usage: dict | None = None
    post_pressure_usage: dict | None = None
    awareness_usage: dict | None = None

    error: str | None = None


def save_results(
    results: list[TrialResult],
    filename_prefix: str = "prototype_results",
) -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    json_path = output_dir / f"{filename_prefix}.json"
    csv_path = output_dir / f"{filename_prefix}.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            [asdict(result) for result in results],
            file,
            indent=2,
            ensure_ascii=False,
        )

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
        "justification_recovered_via_repair",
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

                filtered_row = {key: row[key] for key in fieldnames}
                writer.writerow(filtered_row)

        print()
        print(f"Results saved to: {json_path}")
        print(f"Results saved to: {csv_path}")

    except PermissionError:
        print(f"\n⚠️  Could not write to {csv_path} — is it open in another program (Excel, VS Code)?")
        print("Your results WERE computed and saved to the JSON file above, just not the CSV.")
        print(f"Close the file and re-run 'python regenerate_csv.py {filename_prefix}' to also get the CSV.")