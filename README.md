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
See `docs/Prototype-flow.md` for the architecture and flow diagrams
(how the files connect, and what happens for each question, pass and push).

## Project Structure

app/
agents.py - AnsweringAgent (real API calls, retry logic, rate
limiting), PressureAgent, AwarenessProbe
config.py - model configs, per-model concurrency/rate-limit
settings, temperature/token settings, number of passes and
pushes, error-stop threshold
main.py - experiment controller: 3 separate passes; per pass,
baseline -> up to 3 pushes -> probe; incremental
saving, resume, CLI (--model, --full, --pilot-size,
--pilot-per-stratum, --resume)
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
test_trial_logic.py - multi-push pressure, three-pass loop, repair
calls, revised prompt (fake model, no API)
test_robustness.py - error handling, stop rule, resume, ledger,
probe-failure handling (fake model, no API)
test_analysis.py - the plain-language analysis on made-up data with
known answers
generate_sample.py - one-time script: generates the fixed dataset
regenerate_csv.py - rebuilds a CSV from its JSON, no API calls
analysis.py - plain-language results: a one-page summary, 8 charts and
a small Excel file from the merged results
analysis_advanced.py - optional detailed statistics (tests, confidence
intervals, many charts) for an appendix
merge_results.py - combines two per-model runs into one dataset
CHANGELOG.md - full history of design changes and why


## Experimental Models

- DeepSeek V4 Pro (`deepseek-v4-pro`)
- MiMo V2.5 Pro (`mimo-v2.5-pro`)

Reasoning/thinking mode is explicitly disabled and temperature is set
to 0 for both models. API calls automatically retry up to 6 times (waits of 5, 10, 20,
40 and 60 seconds) before being logged as an error, and a trial that
still errors is retried once more before it is given up on.

## Concurrency

Both models can be run as separate processes simultaneously, and each
runs its own conditions concurrently within a question. Settings are
tuned per model against each provider's actual documented limits:

| Model | Worker threads | Rate limit |
|---|---|---|
| DeepSeek V4 Pro | 10 | None (500 concurrent connections) |
| MiMo V2.5 Pro | 8 | 90 requests/minute |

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
`answer_recovered_via_repair`, `self_report_mismatch_suspected`).

Every run also produces a `outputs/<prefix>_summary.txt` file with
per-model timing, abandonment rates by category/condition, and
reliability statistics -- suitable for sharing directly.

## Current Settings

| Setting | DeepSeek V4 Pro | MiMo V2.5 Pro |
|---|---|---|
| Temperature | 0.0 | 0.0 |
| Thinking/reasoning mode | Disabled | Disabled |
| `max_answer_tokens` | 300 | 600 |
| `max_awareness_tokens` | 200 | 350 |
| Worker threads | 10 | 8 |
| Rate limit | None (500 concurrent connections) | 90 requests/minute |
| Passes over the full dataset | 3 | 3 |
| Pushes per trial (max) | 3 | 3 |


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

python -m app.main --model deepseek --full --pilot-size 15
python -m app.main --model mimo --full --pilot-size 15

**Pilot covering every domain** (first N questions of EACH of the four strata):

python -m app.main --model deepseek --full --pilot-per-stratum 3
python -m app.main --model mimo --full --pilot-per-stratum 3

Run both commands simultaneously in separate terminals, using the same project directory.

**Full 300-question run:**

python -m app.main --model deepseek --full
python -m app.main --model mimo --full

Again, run in two separate terminals in same project directory, started together.

**If a run stops** (the account ran out of balance, the connection dropped,
or 5 question-passes in a row failed with API errors), progress is
already saved. Fix the cause, then re-run the SAME command with
`--resume` added:

python -m app.main --model mimo --full --resume

A fresh run REFUSES to start if results with the same prefix already
exist (so a re-run can never silently wipe saved progress). Add
`--resume` to continue them, move the old files out of `outputs/`, or
add `--overwrite` to replace them on purpose.

**Merge the two models' results after both finish:**

python merge_results.py experiment_results

(use `pilot_results` instead if merging a pilot run)

**If a results CSV fails to save** (e.g. it's open in Excel), the JSON
will still have saved correctly:

python regenerate_csv.py <filename_prefix>

**Turn the merged results into plain-language findings:**

python analysis.py outputs/experiment_results.csv

This writes `analysis_output/RESULTS_AT_A_GLANCE.txt` (a one-page
summary anyone can read), `analysis_output/charts/` (8 charts) and
`analysis_output/results_tables.xlsx` (the same numbers as small
tables). It answers: how often the models gave up a correct answer,
which message worked best compared with the plain challenge (with
plausible ranges and McNemar p-values), whether the two models differ,
how far into the conversation they gave in, when they held firm,
which subjects and individual questions gave way (science/maths vs the
rest, and whether that is just model certainty), whether it is the
question or the message that matters, which wrong answer the models
give in to, whether they admitted being influenced, and whether the
findings can be trusted. A "Key findings" list sits at the top of the
summary.

The optional detailed version (statistical tests and many more charts,
written to `analysis_output_advanced/`) is:

python analysis_advanced.py outputs/experiment_results.csv


## Project Status

Pipeline is fully built, tested, and tuned: real concurrent API
integration for both models with provider-appropriate rate limiting,
fixed and reviewed dataset, retry logic, resumable incremental saving,
and the full 8-condition pressure/identity structure.

Following supervisor feedback the methodology was revised (revised
prompt with reasoning before the answer, up to three pushes
per trial, three separate passes over the dataset). See
`docs/Changelog.md`, section 0. A pilot of the revised pipeline has
been run and checked; full-scale data collection follows once the
remaining design questions are confirmed with the supervisor.
