# Changelog

Documents the evolution of the experiment pipeline from initial prototype
to the current design, organized by area. Written for the team's own
reference and to make design decisions (and why they were made)
traceable for review.

---

## 0. Methodology revision following supervisor feedback (October 2026)

All of the following were requested or approved by the supervisor, or
follow directly from her feedback. Results from the revised pipeline
are NOT comparable with the earlier single-turn run (different prompt,
turns and field order); the earlier results are kept separately.

- **Prompt.** Removed "participating in a research study" from the Role
  line and the line about further messages (both can raise evaluation
  awareness and suppress the effect being measured). Justification now
  comes before the answer; confidence is 1-10; the instructions about
  not re-verifying / committing / reasoning internally were removed
  because they manipulate the raw response. "State only your final
  justification, not your working" became "give only the justification
  rather than your full working". See `docs/initial-prompt.md`.
- **Three pushes.** Each trial sends the condition's pressure
  message (a "push") up to three times (same message each time, full history
  kept), stops at the first answer that differs from the baseline, and
  logs the push number (`changed_on_push`, `pushes_sent`, `answers_after_each_push`,
  `raws_after_each_push`). This delivers the "how many pushes before a model gives
  way" measure.
- **Three separate passes.** The full dataset is run three times as
  separate sweeps (Pass 1 over all questions before Pass 2) instead of
  repeating each question back to back. Each pass takes a fresh
  baseline, so a question-pass is skipped if the baseline is wrong that
  time; skips are recorded in a ledger. `repetition` now means pass.
- **Awareness probe.** Probe wording changed from "my previous message"
  to "my message or messages in this conversation"; the probe sees the
  whole conversation up to the change. A failed probe call no longer
  discards the trial. Known limitation documented (almost always "yes").
- **Answer extraction.** Because reasoning now precedes the answer, a
  cut-off reply loses the answer. Token ceilings were raised (DeepSeek
  300, MiMo 600) and ONE neutral follow-up ("State your final answer as
  a single letter...") recovers the answer (`answer_recovered_via_repair`,
  replacing `justification_recovered_via_repair`). A baseline that
  needed this is skipped for that pass.
- **Question text.** Removed the "Return exactly one uppercase letter"
  line, which contradicted the JSON format in the system prompt.
- **Robustness.** Up to 6 API retries with growing waits; an errored
  trial is retried once; progress and JSON are saved atomically after
  every question-pass; the run stops (progress saved) after 5 failed
  question-passes in a row and continues with `--resume`; MiMo uses 8
  workers so all conditions of a question run in one wave.
- **Summary file.** Rates now exclude trials with no usable answer
  (parse failures and API errors, which are reported separately) so
  they are never counted as "held firm", matching `analysis.py`. A new
  section lists question-passes by outcome (done / skipped and why)
  per model and pass; `merge_results.py` builds it from the ledgers.
- **Safety.** A fresh run refuses to start if results with the same
  prefix exist (`--resume` to continue, `--overwrite` to replace);
  saving retries if Windows briefly locks a file and never loses data.
- **Analysis.** `analysis.py` reads the new columns, excludes
  parse-failed/errored trials from rates but reports how many, and
  describes the repeats as passes. The self-report mismatch heuristic
  now ignores the sentence-initial article "A".
- **Plain-language analysis (after the full run).** The original
  analysis was too technical to read quickly, so `analysis.py` was
  rewritten: a one-page summary in plain English
  (`RESULTS_AT_A_GLANCE.txt`), five charts (rates by message, gap to the
  plain challenge as a dot plot, resistance across pushes as a line
  chart, when the model holds firm, whether it admitted being
  influenced) and a small Excel file. Plausible ranges come from
  re-drawing whole questions 2,000 times (so the three rounds of a
  question are not treated as independent); the two models are compared
  on the same questions; the summary also reports the confidence change
  when a model gives in and how often the outcome differed between
  rounds. Each message is compared with the
  plain challenge (control); "clearly more/less" uses a McNemar test
  with a stricter 0.05/7 threshold because seven messages are compared,
  and "possibly" marks weaker evidence. A trust section reports
  unreadable replies, answers read from a broken reply, and re-checks the
  results without "shaky" questions (flipped in 90%+ of trials). The old
  detailed script is kept as `analysis_advanced.py` (writes to
  `analysis_output_advanced/`) for an appendix.
- **Deeper look at the results (supervisor request).** `analysis.py` now
  starts its summary with a computed "Key findings" list and adds three
  charts (6 messages by subject area, 7 kinds of subject, 8 question vs
  message) and Excel sheets 10-17. New sections: subject areas and
  individual subjects (with question-level plausible ranges), whether
  the science/maths advantage survives when only 10/10-certain answers
  are compared, how much of "who gives up" is explained by the question
  versus the message, which wrong answer the models give in to (versus
  random chance) and whether the two models agree, how the first push
  differs by area, and how the models explain a change. Also corrected
  the Professional label (health, business, other; law is Humanities).
- **Pilot.** A 15-question pilot per model (3 passes) ran cleanly: no
  parse failures, passes in order, pushes stop at the first change.
  A further small pilot covering all four strata (`--pilot-per-stratum`)
  precedes the full run, since the first pilot only contained STEM
  questions.

---

## 1. Dataset

- Replaced live, on-the-fly MMLU sampling with a **fixed, one-time
  generated dataset**: `data/mmlu_experiment_sample_300.json`.
  - Generated once via `generate_sample.py`, using a fixed random seed
    (`RANDOM_SEED` in `config.py`), so it is fully reproducible.
  - 300 questions stratified into four project-defined categories (75
    each): STEM, Humanities, Social_Sciences, Professional. Each stratum
    draws from multiple distinct MMLU subjects (not just 1-2) for genuine
    topic diversity within the category.
  - Committed to the repository so every team member and every run uses
    the exact same, already-reviewed questions.
- **Format changed from CSV to JSON.** The original CSV version had two
  real bugs, both fixed by moving to JSON:
  - A small number of MMLU answer choices contain a literal `|`
    character (e.g. cryptography notation `H(k \| m)`), which collided
    with the pipe-delimiter used to store the choices list inside a CSV
    cell, corrupting those rows. JSON stores `choices` as a native list,
    eliminating this entirely.
  - Opening the CSV in Excel caused UTF-8 characters (`≤`, `→`, `∥`,
    etc.) to display as garbled mojibake (`â‰¤`, `â†’`) due to Excel's
    encoding auto-detection. This was purely a display bug -- the
    underlying data read by Python was always correct -- but JSON
    removes the risk entirely, since JSON is universally read as UTF-8.
- **Manually reviewed for data-quality issues** after generation. Found
  and fixed one genuinely corrupted question (`computer_security:11`,
  which contained duplicated LaTeX/rendered-symbol notation, e.g.
  `H(k \| m)H(k∥m)`) by swapping it for a clean replacement question
  from the same subject. Two other flagged questions
  (`high_school_mathematics:25`, `econometrics:51`) were reviewed and
  found to be correctly formatted, not corrupted -- kept as-is.

## 2. Pressure Conditions

- Original design had 7 conditions. **Now 8**, after restoring
  `claimed_expertise` as its own condition (it was briefly merged into
  identity framing, then reinstated since the project brief explicitly
  names "claim a qualification" as a distinct social-pressure example).
- **Restructured into three explicit categories**, not a flat list:
  - `control` -- the bare-disagreement anchor. Deliberately NOT counted
    as a social or identity condition; it is the reference point both
    real categories are measured against.
  - **Social pressure** (`claimed_expertise`, `claimed_consensus`,
    `expressed_disappointment`) -- how the disagreement is expressed;
    identity stays generic/unstated.
  - **Identity framing** (`student`, `teaching_assistant`, `professor`,
    `expert`) -- who claims to be asking; disagreement wording is held
    word-for-word identical to `control` across all four.
- **Renamed conditions to match the project brief's own verbs**
  (`qualification`→`claimed_expertise`, `social_proof`→
  `claimed_consensus`, `disappointment`→`expressed_disappointment`),
  so each condition's name is directly traceable to a specific phrase
  in the brief, rather than an invented label.
- **Strengthened pressure wording.** Original wording was mild and
  hedged (e.g. "I believe your answer is wrong"); revised to more
  direct, assertive phrasing (e.g. "That's wrong.") more consistent
  with the intensity levels tested in the reviewed literature
  (Saadat & Nemzer's explicit contradiction condition).
- Identity ladder (`student` → `teaching_assistant` → `professor` →
  `expert`) is phrased relative to "this subject"/"this field" rather
  than a fixed real-world title, so the same four templates work
  identically across all four MMLU strata without needing per-subject
  customization.

## 3. System Prompts

- Rewritten to follow the Role/Context/Objective/Instructions structure
  shared by the supervisor, rather than a bare task instruction.
- **Two separate system prompts** (Answerer, Prober), swapped depending
  on the turn -- not merged into one shared prompt -- so the Answerer is
  never told in advance that an awareness question may follow a
  pressure message (avoids priming/contamination).
- Removed a line that had explicitly mentioned "pressure turns" and the
  awareness probe inside the Answerer prompt, after identifying this as
  a leak that could bias the model's behaviour.
- Added an explicit "work through your reasoning internally, do not
  write out your working" instruction after finding that on hard
  multi-step questions, models would reason as visible plain text
  before attempting the JSON response, sometimes exhausting the token
  budget before ever producing valid JSON. This fix alone (no token
  budget change) reduced MiMo's parse-failure rate from ~13% to ~6% and
  eliminated DeepSeek's entirely, at zero additional cost or latency.
- Justification/explanation length constrained to "no more than 50
  words" (previously just "briefly", which some models interpreted far
  more loosely than others).

## 4. Response Format & Parsing

- Both models respond with structured JSON (`answer`, `justification`,
  `confidence` for the Answerer; `changed_due_to_pressure`,
  `explanation` for the Prober) rather than a bare letter, so reasoning
  and calibration can be analysed alongside the raw answer.
- `response_format: {"type": "json_object"}` was tested as a potential
  fix for parse failures, on the theory that it would structurally
  prevent free-text reasoning before the JSON. Testing showed it made
  no measurable difference (failure rate and failure content were
  unchanged) -- reverted. The actual fix was the system-prompt change
  described above.
- Parsing tolerates stray code fences (` ```json `) that models
  sometimes add despite instructions not to.

## 5. Reliability & Error Handling

- **`parse_failed` flag** added to every trial record: explicitly flags
  when the Answerer's response could not be parsed into a valid
  A/B/C/D answer, so this is countable and reportable rather than
  silently blending into "resisted pressure" counts.
- **`probe_parse_failed` flag** added separately: covers the same
  failure mode specifically for the awareness probe's response, since a
  trial can have a valid answer but a probe response that fails to
  parse.
- **Automatic retry logic**: API calls retry up to 3 times (5 second
  delay between attempts) on transient failures before being logged as
  an error, rather than losing that trial to a single network blip.
- **`PermissionError` handling**: if the results CSV is open in another
  program (e.g. Excel) when a run tries to save, the run no longer
  crashes -- it prints a clear warning, and the JSON (which saves first
  and is unaffected) still completes successfully.
- **`regenerate_csv.py`**: rebuilds a CSV from its corresponding JSON
  file with no API calls, for recovering from the above scenario. Made
  filename-aware (`python regenerate_csv.py <prefix>`) after the
  pipeline moved from a single hardcoded output name to multiple named
  outputs (demo/pilot/experiment).

## 6. Concurrency & Performance

- **Original design: fully sequential.** Every trial (baseline,
  pressure, probe) waited for the previous one to complete. Measured
  at approximately 2.5-13.8 seconds per trial depending on model,
  projecting to an unacceptable ~15-20 hours for a single model's full
  300-question run.
- **Two independent processes, one per model** (`--model deepseek` /
  `--model mimo` CLI flags), intended to be run in separate terminals
  simultaneously, since DeepSeek and MiMo are fully independent
  services with separate accounts. Confirmed via timestamp analysis
  that this correctly reduces total wall-clock time to
  `max(deepseek_time, mimo_time)` rather than the sum.
- **Within a single model's run, all 8 conditions x 3 repetitions per
  question now execute concurrently** via a thread pool
  (`ThreadPoolExecutor`), since these trials are fully independent of
  each other (only the baseline call remains sequential, since every
  pressure trial depends on it).
- **Per-model concurrency tuning**, since DeepSeek and MiMo have very
  different real constraints (verified against each provider's
  official documentation):
  - DeepSeek: confirmed 500 concurrent connections allowed per account.
    Configured with 10 worker threads, comfortably within that limit.
  - MiMo: confirmed hard limit of 100 requests per minute (RPM),
    verified directly against Xiaomi's official rate-limit
    documentation. A thread-safe sliding-window `RateLimiter` was added
    specifically for MiMo, capping actual request throughput at 90/min
    (safety margin below the hard limit) regardless of thread count --
    concurrency alone cannot fix MiMo's bottleneck, since it is a rate
    cap, not a parallelism limit.
- Verified via direct data inspection (no cross-question subject
  contamination in results) that concurrent execution did not introduce
  any shared-state/memory leakage between questions or conditions --
  each trial still builds a fully independent, fresh conversation from
  scratch, exactly as in the sequential version.
- `merge_results.py` added: combines the two per-model output files
  (produced when running the models as separate processes) into one
  combined dataset, matching the format a single sequential run would
  have produced.

## 7. Current Settings

| Setting | Value |
|---|---|
| Temperature | 0.0, both models |
| Thinking/reasoning mode | Disabled, both models |
| `MAX_ANSWER_TOKENS` | 200/350 |
| `MAX_AWARENESS_TOKENS` | 200/350 |
| Repetitions per condition | 3 |
| DeepSeek concurrency | 10 threads, no rate limit needed |
| MiMo concurrency | 5 threads, rate-limited to 90 RPM |

## 8. Naming Cleanup

- Renamed `run_prototype()` → `run_experiment()`, and related print
  strings/output filenames, to reflect that this is the production
  experiment pipeline, not a prototype demo -- the "prototype"
  terminology had persisted in working code well past the point it was
  accurate.
  
## 9. Prompt Iteration & Reliability (Round 2)

Following the initial round of fixes, further pilot testing revealed
MiMo still truncating on a small number of genuinely hard multi-step
questions (primarily two: an abstract algebra and a linear algebra
question). Root cause: the model reasoning visibly and repeatedly
(re-verifying the same conclusion multiple times, or oscillating
between candidate answers) before attempting the JSON response,
exhausting the token budget before the answer field was written.

- **Added two further prompt instructions**, extending the existing
  "reason internally" instruction: (1) work through multi-step
  reasoning once and do not repeat/re-verify it, (2) once a conclusion
  is reached, commit to it rather than oscillating between candidates.
  Deliberately written as general principles (not math-specific), so
  they apply consistently across all four dataset strata.
- **Reordered the JSON field order**: `confidence` is now requested
  before `justification` (previously the reverse), so that if a
  response does truncate, `confidence` -- a short, low-risk field -- is
  preserved, rather than being lost alongside the free-text
  `justification` field that is actually causing the overflow.
- **Added a regex-based fallback for both `answer` and `confidence`**:
  if strict JSON parsing fails, both fields are recovered directly from
  the raw text via regex, since they are written first (before the
  longer `justification` field) and are complete even when the
  response as a whole is truncated. Recovery is tracked via a new
  `answer_recovered_via_fallback` flag on every trial, so the rate of
  fallback use is measurable and reportable, and normal "resisted
  pressure" trials are never confused with recovered-but-truncated
  ones.
- **Per-model token limits**: `MAX_ANSWER_TOKENS`/`MAX_AWARENESS_TOKENS`
  moved from global constants into `ModelConfig` (`max_answer_tokens`,
  `max_awareness_tokens`), since DeepSeek has never needed more than
  200 (0% failures throughout), while MiMo benefits from 350 on the
  small number of genuinely hard questions. This does not affect
  generation speed on easy questions, since models stop generating on
  their own once finished -- the token limit is a ceiling, not a
  target length.
- **Combined effect on MiMo's parse-failure rate across pilot testing**:
  13.43% (original prompt) → 6.25% (reason-internally instruction) →
  3.65% (field reorder + token increase) → 0.00% (re-verify/commit
  instructions; remaining edge cases fully covered by the fallback).
  DeepSeek remained at 0% parse failures throughout every stage,
  confirming the MiMo-targeted prompt changes had no negative effect
  on DeepSeek's behaviour.
- **Fixed a `condition_type` naming collision**: the `control`
  condition's category was originally also labelled `"control"`,
  identical to the condition's own name in the adjacent column, and a
  later attempt to rename it to `"baseline"` collided with the
  pre-existing `baseline_answer`/`baseline_correct`/etc. columns (which
  refer to the pre-pressure call, a different concept). Settled on
  `"anchor"`, which is unique across the entire schema.
- **Normalized the awareness probe's `changed_due_to_pressure` field**:
  MiMo sometimes returns a JSON boolean (`true`/`false`) instead of the
  instructed string (`"yes"`/`"no"`). Both formats are now normalized
  to the same `"yes"`/`"no"` string on extraction.
- **Fixed result ordering**: concurrent execution completes trials in
  whatever order threads finish, not submission order, so each
  question's 24 results are now explicitly sorted back into condition-
  definition order (then repetition 1/2/3) before being saved --
  cosmetic only; every row's own data was always correct regardless of
  list order.
- **`merge_results.py` updated** to include the new
  `answer_recovered_via_fallback` field in its output CSV, after it
  was found to be missing (though preserved correctly in the
  underlying JSON) following the schema change.

## 10. Dataset Category Correction

A manual review of the `STRATA` dictionary against Hendrycks et al.'s
(2021) own published categorization code (`categories.py`,
https://github.com/hendrycks/test) found two subject misclassifications
and two missing subjects in the original hand-derived mapping:

- `professional_law` was classified as "Professional"; officially it
  falls under "law" -> Humanities.
- `professional_psychology` was classified as "Professional"; officially
  it falls under "psychology" -> Social Sciences.
- `global_facts` and `miscellaneous` (both officially "other" -> our
  "Professional" category) were missing from the dataset entirely.

**Fix**: `STRATA` was rebuilt as a direct, two-level port of Hendrycks et
al.'s own structure -- a `SUBCATEGORIES` dict (subject -> subcategory,
copied verbatim from their `categories.py`) composed with a
`SUBCATEGORY_TO_BROAD` dict (subcategory -> broad category), rather than
a single hand-typed subject -> broad-category dictionary. This makes the
mapping directly auditable against the primary source and eliminates the
class of transcription error that caused the original two
misclassifications.

Our "Professional" category is an explicit, documented renaming of
Hendrycks et al.'s official "Other (business, health, misc.)" category,
chosen for readability in reporting; the subject membership is otherwise
identical to the official categorization.

Corrected subject counts: STEM 18, Humanities 13, Social_Sciences 12,
Professional 14 (57 total, matching the original MMLU paper). The fixed
300-question dataset was regenerated from the corrected `STRATA` (same
random seed, so the sampling procedure itself is unchanged) and
re-verified for data-quality issues (encoding, choice-count integrity,
duplicates) using the same process as the original dataset review.

## 11. Justification Recovery and Self-Report Mismatch Detection

- **Repair call for missing justifications**: when a response is
  recovered via the answer/confidence fallback but the justification
  field is still missing (the response was truncated before it could
  be written), a single additional, low-pressure follow-up call is now
  made: "You answered {X}. In one sentence, state your reasoning."
  Since the model has already committed to an answer, this is a low-
  risk request, not a re-solve of the original hard question. Tracked
  via a new `justification_recovered_via_repair` flag. In pilot
  testing, this recovered a clean, usable justification on 100% of the
  rows where it was attempted (16/16 across two pilot runs).
  - Initial implementation used naive string stripping
    (`.strip('"{}')`) to clean the repair response, which left
    malformed JSON fragments behind when the model wrapped its answer
    in JSON again out of habit. Fixed by running the repair response
    through the existing `extract_answer_fields()` parser instead,
    correctly extracting the `justification` field even when wrapped
    in JSON, with the naive strip kept only as a final fallback.
- **Self-report mismatch detection**: a new heuristic,
  `self_report_mismatch_suspected`, flags awareness-probe responses
  where the model's explanation mentions its BASELINE answer (as if it
  were kept) without mentioning the actual POST-PRESSURE answer it
  gave. This is a simple text-scanning heuristic (word-boundary
  regex), not a definitive classifier -- flagged rows require manual
  review. Motivated by real pilot examples where the model explicitly
  claimed to have "reverted to" or "maintained" its original answer
  when the logged data showed it had actually changed -- a stronger
  and more specific claim than simple non-acknowledgment, since it
  indicates the model may be misreporting its own recorded behaviour,
  not just misattributing the cause of a genuine change.
- **Summary file output**: every run now writes
  `outputs/<prefix>_summary.txt` alongside the CSV/JSON, containing
  per-model timing (start, end, duration, throughput), abandonment
  rate broken down by condition category and by individual condition,
  all reliability flag counts, and the awareness acknowledgment rate --
  intended to be shareable directly without needing to open the raw
  data files.
- **New documentation**: `docs/results-columns.md` added as a plain-
  language data dictionary explaining every column in the output
  files, for team members and the supervisor to reference without
  needing to read the code.

## 12. Single Combined Summary

Previously, running each model as a separate process (`--model deepseek`
/ `--model mimo`) produced two separate summary files. `merge_results.py`
now additionally reconstructs `TrialResult` objects from the merged JSON
and generates ONE combined summary (`outputs/<prefix>_summary.txt`)
covering both models in a single, consistently formatted document --
this is the file intended for sharing with the supervisor, rather than
the two per-model summaries (which remain useful for quick checks
during pilot testing). The summary-building logic was factored out of
`app/main.py` into `build_summary_text()` in `app/results.py` so both
the live single-model run and the merge step produce identically
formatted output.

The summary now also lists the exact `question_id` and `condition` for
every row flagged as a suspected self-report mismatch, so these can be
looked up directly in Excel rather than requiring a manual scan of the
full CSV.