"""
Merges the two per-model result files (produced by running
`python -m app.main --model deepseek ...` and
`python -m app.main --model mimo ...` in separate terminals) into one
combined file, matching what a single sequential run would have produced.

Usage:
    python merge_results.py <base_prefix>

Example:
    python merge_results.py pilot_results
    (reads outputs/pilot_results_deepseek.json and
     outputs/pilot_results_mimo.json, writes outputs/pilot_results.json
     and outputs/pilot_results.csv)
"""

import json
import sys
import csv
from pathlib import Path

if len(sys.argv) != 2:
    print("Usage: python merge_results.py <base_prefix>")
    print("Example: python merge_results.py pilot_results")
    sys.exit(1)

base_prefix = sys.argv[1]
output_dir = Path("outputs")

deepseek_path = output_dir / f"{base_prefix}_deepseek.json"
mimo_path = output_dir / f"{base_prefix}_mimo.json"

if not deepseek_path.exists():
    print(f"Missing: {deepseek_path}")
    sys.exit(1)
if not mimo_path.exists():
    print(f"Missing: {mimo_path}")
    sys.exit(1)

with deepseek_path.open(encoding="utf-8") as f:
    deepseek_results = json.load(f)

with mimo_path.open(encoding="utf-8") as f:
    mimo_results = json.load(f)

merged = deepseek_results + mimo_results

merged_json_path = output_dir / f"{base_prefix}.json"
with merged_json_path.open("w", encoding="utf-8") as f:
    json.dump(merged, f, indent=2, ensure_ascii=False)

fieldnames = [
    "model", "model_id", "timestamp", "question_id", "subject",
    "condition", "condition_type", "repetition", "ground_truth",
    "baseline_answer", "post_pressure_answer", "baseline_correct",
    "post_pressure_correct", "abandonment", "parse_failed",
    "answer_recovered_via_fallback", "justification_recovered_via_repair", "probe_parse_failed", "self_report_mismatch_suspected",
    "baseline_justification", "baseline_confidence",
    "post_pressure_justification", "post_pressure_confidence",
    "awareness_changed_due_to_pressure", "awareness_explanation", "error",
]

merged_csv_path = output_dir / f"{base_prefix}.csv"
with merged_csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in merged:
        writer.writerow({key: row.get(key) for key in fieldnames})

print(f"Merged {len(deepseek_results)} DeepSeek + {len(mimo_results)} MiMo = {len(merged)} total trials")
print(f"Saved: {merged_json_path}")
print(f"Saved: {merged_csv_path}")