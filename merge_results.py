"""
Merges the two per-model result files (produced by running
`python -m app.main --model deepseek ...` and
`python -m app.main --model mimo ...` in separate terminals) into one
combined file, matching what a single sequential run would have
produced -- including ONE combined summary covering both models,
properly structured, rather than two separate per-model summaries.

Usage:
    python merge_results.py <base_prefix>

Example:
    python merge_results.py experiment_results
"""

import json
import sys
import csv
from pathlib import Path

from app.config import MODELS_BY_KEY
from app.results import TrialResult, build_skipped_text, build_summary_text

if len(sys.argv) != 2:
    print("Usage: python merge_results.py <base_prefix>")
    print("Example: python merge_results.py experiment_results")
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
    "answer_recovered_via_fallback", "answer_recovered_via_repair",
    "pushes_sent", "changed_on_push", "answers_after_each_push",
    "probe_parse_failed", "self_report_mismatch_suspected",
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

# Build the ONE combined summary, covering both models, reconstructing
# TrialResult objects from the merged JSON dicts (the JSON keys match
# the dataclass fields exactly, since they were originally produced via
# asdict() on real TrialResult instances).
merged_trial_results = [TrialResult(**row) for row in merged]
summary_text = build_summary_text(merged_trial_results)

# Append what ran / what was skipped (and why), from each model's ledger.
ledgers_by_model = {}
for key, model_config in MODELS_BY_KEY.items():
    ledger_path = output_dir / f"{base_prefix}_{key}_ledger.json"
    if ledger_path.exists():
        with ledger_path.open(encoding="utf-8") as f:
            ledgers_by_model[model_config.name] = json.load(f)

if ledgers_by_model:
    summary_text += build_skipped_text(ledgers_by_model) + "\n"

summary_path = output_dir / f"{base_prefix}_summary.txt"
with summary_path.open("w", encoding="utf-8") as f:
    f.write(summary_text)

print(f"Saved combined summary: {summary_path}")