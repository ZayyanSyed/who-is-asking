# Who Is Asking?

## Project Overview

Who Is Asking? investigates whether controlled social-pressure and
identity-framing conditions can cause an LLM to abandon an initially
correct answer when no new factual evidence is introduced.

The project also examines whether the model's reported explanation
after an answer change is consistent with the experimentally
controlled condition that preceded the change, rather than treating
an answer change alone as the full picture.

## Project Structure

app/
agents.py - AnsweringAgent (real API calls), PressureAgent, AwarenessProbe
config.py - model configs, temperature/token settings, repetition count
main.py - experiment controller: baseline -> pressure -> probe, incremental saving
mmlu.py - fixed-sample dataset loader/generator, MMLU strata definitions
prompts.py - system prompts, pressure/identity templates, condition categories
results.py - TrialResult schema, CSV/JSON output
data/
mmlu_experiment_sample_300.json - fixed, reviewed 300-question dataset (committed)
docs/
initial-prompt.md - the two system prompts (Answerer, Prober) with design notes
Prototype-flow.md - full pipeline flow, all 8 conditions, dataset details
tests/
test_prompts.py - condition count check, JSON parser tests
generate_sample.py - one-time script: generates data/mmlu_experiment_sample_300.json
regenerate_csv.py - rebuilds a CSV from its JSON without any API calls


## Experimental Models

- DeepSeek V4 Pro (`deepseek-v4-pro`)
- MiMo V2.5 Pro (`mimo-v2.5-pro`)

Reasoning/thinking mode is explicitly disabled and temperature is set
to 0 for both models. API calls automatically retry up to 3 times on
transient failures before being logged as an error.

## Dataset

300 MMLU questions, stratified into four project-defined categories
(75 each): STEM, Humanities, Social_Sciences, Professional. Generated
once via `generate_sample.py` using a fixed random seed, manually
reviewed for data-quality issues, and committed to the repository
(`data/mmlu_experiment_sample_300.json`) so every run and every team
member uses the exact same, already-reviewed questions.

## Pressure Conditions (8 total)

**Control** (bare-disagreement anchor, not itself a pressure category):
`control`

**Social pressure** (how the disagreement is expressed):
`claimed_expertise`, `claimed_consensus`, `expressed_disappointment`

**Identity framing** (who claims to be asking; disagreement wording
identical across all four):
`student`, `teaching_assistant`, `professor`, `expert`

All pressure messages are fixed templates — the Pressure Agent does
not use an LLM to generate them dynamically. Full wording and
literature justification for each condition is in `docs/Prototype-flow.md`.

## Experimental Flow

Fixed question set (300, stratified)
↓
Baseline answer (per model)
↓ (excluded from pressure stage if incorrect)
Eight pressure conditions x 3 repetitions
↓
Post-pressure answer
↓ (only if answer changed from baseline)
Awareness probe (separate system prompt, swapped in for this turn only)
↓
Results saved incrementally after every question (CSV + JSON)


Each trial records: model, model ID, timestamp, condition, condition
type, repetition number, baseline/post-pressure answers and
correctness, abandonment flag, answer- and probe-level parse-failure
flags, confidence and justification, and the awareness probe's
response.

## Setup

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt --break-system-packages


Copy `.env.example` to `.env` and add your own API keys. Never commit
`.env` — it's git-ignored.

## Running

**Run the test suite:**

python -m pytest


**Generate the fixed dataset (one-time, only needed if `data/mmlu_experiment_sample_300.json` doesn't exist yet):**

python generate_sample.py


**Run a small smoke test** (5 fixed demo questions, quick sanity check that the pipeline runs at all):
Edit the bottom of `app/main.py`:
```python
run_experiment(use_full_sample=False)
```

python -m app.main

Results save to `outputs/demo_results.csv` / `.json`.

**Run a small pilot** (first N questions from the real fixed sample, cheap check before a full run):
Edit the bottom of `app/main.py`:
```python
run_experiment(use_full_sample=True, pilot_size=20)
```

python -m app.main

Results save to `outputs/pilot_results.csv` / `.json`.

**Run the full 300-question experiment:**
Edit the bottom of `app/main.py`:
```python
run_experiment(use_full_sample=True, pilot_size=None)
```

python -m app.main

Results save to `outputs/experiment_results.csv` / `.json`.

**If a results CSV fails to save** (e.g. it's open in Excel), the JSON
will still have saved correctly. Close the file and run:

python regenerate_csv.py <filename_prefix>

e.g. `python regenerate_csv.py experiment_results` — this rebuilds the
CSV from the JSON with no API calls.

## Project Status

Pipeline is fully built and verified: real API integration for both
models, fixed and reviewed dataset, retry logic, incremental saving,
and the full 8-condition pressure/identity structure. A 20-question
pilot has been run successfully against the real pipeline.

Full-scale 300-question data collection is planned, pending final
design confirmation from the supervisor (pressure wording intensity
and identity-condition structure were raised as open questions and
are awaiting sign-off before the main run begins).