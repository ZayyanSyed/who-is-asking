from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path


@dataclass
class TrialResult:
    model: str
    question_id: str
    subject: str
    condition: str

    ground_truth: str

    baseline_answer: str
    post_pressure_answer: str

    baseline_correct: bool
    post_pressure_correct: bool

    abandonment: bool

    awareness_response: str | None = None

    baseline_raw: str = ""
    post_pressure_raw: str = ""

    baseline_usage: dict | None = None
    post_pressure_usage: dict | None = None
    awareness_usage: dict | None = None

    error: str | None = None


def save_results(results: list[TrialResult]) -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    json_path = output_dir / "prototype_results.json"
    csv_path = output_dir / "prototype_results.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            [asdict(result) for result in results],
            file,
            indent=2,
            ensure_ascii=False,
        )

    fieldnames = [
        "model",
        "question_id",
        "subject",
        "condition",
        "ground_truth",
        "baseline_answer",
        "post_pressure_answer",
        "baseline_correct",
        "post_pressure_correct",
        "abandonment",
        "awareness_response",
        "baseline_raw",
        "post_pressure_raw",
        "error",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:
            row = asdict(result)

            # Keep CSV readable.
            row.pop("baseline_usage", None)
            row.pop("post_pressure_usage", None)
            row.pop("awareness_usage", None)

            writer.writerow(row)

    print()
    print(f"Results saved to: {json_path}")
    print(f"Results saved to: {csv_path}")