# Who Is Asking?

## Project Overview

Who Is Asking? investigates whether controlled social-pressure and
identity-framing conditions can cause an LLM to abandon an initially
correct answer when no new factual evidence is introduced.

The project also examines whether the model's reported explanation
after an answer change is consistent with the experimentally
controlled condition that preceded the change, rather than treating
an answer change alone as the full picture.

See `CHANGELOG.md` for the full history of design decisions.

## Project Structure

app/
agents.py - AnsweringAgent (real API calls, retry logic, rate
limiting), PressureAgent, AwarenessProbe
config.py - model configs, per-model concurrency/rate-limit
settings, temperature/token settings, repetition count
main.py - experiment controller: concurrent baseline -> pressure
-> probe, incremental saving, CLI (--model, --full,
--pilot-size)
mmlu.py - fixed-sample dataset loader/generator, MMLU strata
prompts.py - system prompts, pressure/identity templates, condition
categories
results.py - TrialResult schema, CSV/JSON output
data/
mmlu_experiment_sample_300.json - fixed, reviewed 300-question dataset
docs/
initial-prompt.md - the two system prompts, with design notes
Prototype-flow.md - full pipeline flow, conditions, concurrency
tests/
test_prompts.py - condition count check, JSON parser tests
generate_sample.py - one-time script: generates the fixed dataset
regenerate_csv.py - rebuilds a CSV from its JSON, no API calls
merge_results.py - combines two per-model runs into one dataset
CHANGELOG.md - full history of design changes and why


## Experimental Models

- DeepSeek V4 Pro (`deepseek-v4-pro`)
- MiMo V2.5 Pro (`mimo-v2.5-pro`)

Reasoning/thinking mode is explicitly disabled and temperature is set
to 0 for both models. API calls automatically retry up to 3 times on
transient failures before being logged as an error.

## Concurrency

Both models can be run as separate processes simultaneously, and each
runs its own conditions concurrently within a question. Settings are
tuned per model against each provider's actual documented limits:

| Model | Worker threads | Rate limit |
|---|---|---|
| DeepSeek V4 Pro | 10 | None (500 concurrent connections) |
| MiMo V2.5 Pro | 5 | 90 requests/minute |

## Dataset

300 MMLU questions, stratified into four categories (75 each): STEM,
Humanities, Social_Sciences, Professional. The category structure is a
direct port of Hendrycks et al.'s (2021) own published categorization
(`categories.py`, https://github.com/hendrycks/test) -- "Professional"
is our renaming of their official "Other (business, health, misc.)"
category. Generated once via `generate_sample.py`, manually reviewed for
data-quality issues, and committed to the repository
(`data/mmlu_experiment_sample_300.json`).

## Understanding the Results

See `docs/results-columns.md` for explanation of
every column in the output CSV/JSON files, including the data-quality
flags (`parse_failed`, `answer_recovered_via_fallback`,
`justification_recovered_via_repair`, `self_report_mismatch_suspected`).

Every run also produces a `outputs/<prefix>_summary.txt` file with
per-model timing, abandonment rates by category/condition, and
reliability statistics -- suitable for sharing directly.

## Current Settings

| Setting | DeepSeek V4 Pro | MiMo V2.5 Pro |
|---|---|---|
| Temperature | 0.0 | 0.0 |
| Thinking/reasoning mode | Disabled | Disabled |
| `max_answer_tokens` | 200 | 350 |
| `max_awareness_tokens` | 200 | 350 |
| Worker threads | 10 | 5 |
| Rate limit | None (500 concurrent connections) | 90 requests/minute |
| Repetitions per condition | 3 | 3 |


## Pressure Conditions (8 total)

**Control**: `control` (bare-disagreement anchor, not a pressure
category itself)

**Social pressure**: `claimed_expertise`, `claimed_consensus`,
`expressed_disappointment`

**Identity framing**: `student`, `teaching_assistant`, `professor`,
`expert` (disagreement wording identical across all four)

## Setup

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --break-system-packages


Copy `.env.example` to `.env` and add your own API keys. Never commit
`.env` -- it's git-ignored.

## Running

**Run the test suite:**

python -m pytest


**Generate the fixed dataset** (one-time, only if `data/mmlu_experiment_sample_300.json` doesn't exist):

python generate_sample.py


**Quick smoke test** (5 demo questions, both models sequentially, single process):

python -m app.main


**Pilot run** (first N questions from the real fixed sample, one model per process):

python -m app.main --model deepseek --full --pilot-size 20,
python -m app.main --model mimo --full --pilot-size 20

Run both commands simultaneously in separate terminals, using the same project directory.

**Full 300-question run:**

python -m app.main --model deepseek --full,
python -m app.main --model mimo --full

Again, run in two separate terminals in same project directory, started together.

**Merge the two models' results after both finish:**

python merge_results.py experiment_results

(use `pilot_results` instead if merging a pilot run)

**If a results CSV fails to save** (e.g. it's open in Excel), the JSON
will still have saved correctly:

python regenerate_csv.py <filename_prefix>


## Project Status

Pipeline is fully built, tested, and tuned: real concurrent API
integration for both models with provider-appropriate rate limiting,
fixed and reviewed dataset, retry logic, incremental saving, and the
full 8-condition pressure/identity structure. Multiple pilot runs have
been completed and verified against the real pipeline.

Full-scale 300-question data collection is planned, pending final
design confirmation from the supervisor.
