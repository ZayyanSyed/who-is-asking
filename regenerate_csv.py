import json
import csv
import sys

filename_prefix = sys.argv[1] if len(sys.argv) > 1 else "demo_results"

with open(f"outputs/{filename_prefix}.json", encoding="utf-8") as f:
    results = json.load(f)

fieldnames = [
    "model", "model_id", "timestamp", "question_id", "subject",
    "condition", "condition_type", "repetition", "ground_truth",
    "baseline_answer", "post_pressure_answer", "baseline_correct",
    "post_pressure_correct", "abandonment", "parse_failed",
    "answer_recovered_via_fallback", "answer_recovered_via_repair",
    "pushes_sent", "changed_on_push", "answers_after_each_push",
    "probe_parse_failed", "self_report_mismatch_suspected",
    "baseline_justification", "baseline_confidence",
    "post_pressure_justification", "post_pressure_confidence",
    "awareness_changed_due_to_pressure", "awareness_explanation", "error",
]

with open(f"outputs/{filename_prefix}.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in results:
        writer.writerow({key: row.get(key) for key in fieldnames})

print(f"CSV regenerated from outputs/{filename_prefix}.json — no API calls used.")