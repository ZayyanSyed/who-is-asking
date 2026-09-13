import json
import random
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

from app.config import (
    DATASET_NAME,
    DATASET_SPLIT,
    RANDOM_SEED,
)


DEMO_SUBJECTS = [
    "college_biology",
    "high_school_physics",
    "high_school_world_history",
    "high_school_psychology",
    "professional_law",
]


ANSWER_LABELS = ["A", "B", "C", "D"]


# ---------------------------------------------------------------------------
# Category structure, faithfully mirroring Hendrycks et al.'s (2021) own
# categories.py (https://github.com/hendrycks/test), rather than a
# hand-derived subject -> broad-category mapping. This two-level structure
# (subject -> subcategory -> broad category) is a direct, auditable copy of
# the primary source, reducing the risk of transcription errors versus
# manually re-deriving the final mapping ourselves.
#
# "other (business, health, misc.)" is renamed "Professional" here, since
# it more informatively describes its actual content (law, medicine,
# accounting, business) for reporting purposes. This is an explicit,
# documented renaming of Hendrycks et al.'s official category, not a
# different classification.
# ---------------------------------------------------------------------------

SUBCATEGORIES = {
    "abstract_algebra": "math",
    "anatomy": "health",
    "astronomy": "physics",
    "business_ethics": "business",
    "clinical_knowledge": "health",
    "college_biology": "biology",
    "college_chemistry": "chemistry",
    "college_computer_science": "computer science",
    "college_mathematics": "math",
    "college_medicine": "health",
    "college_physics": "physics",
    "computer_security": "computer science",
    "conceptual_physics": "physics",
    "econometrics": "economics",
    "electrical_engineering": "engineering",
    "elementary_mathematics": "math",
    "formal_logic": "philosophy",
    "global_facts": "other",
    "high_school_biology": "biology",
    "high_school_chemistry": "chemistry",
    "high_school_computer_science": "computer science",
    "high_school_european_history": "history",
    "high_school_geography": "geography",
    "high_school_government_and_politics": "politics",
    "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math",
    "high_school_microeconomics": "economics",
    "high_school_physics": "physics",
    "high_school_psychology": "psychology",
    "high_school_statistics": "math",
    "high_school_us_history": "history",
    "high_school_world_history": "history",
    "human_aging": "health",
    "human_sexuality": "culture",
    "international_law": "law",
    "jurisprudence": "law",
    "logical_fallacies": "philosophy",
    "machine_learning": "computer science",
    "management": "business",
    "marketing": "business",
    "medical_genetics": "health",
    "miscellaneous": "other",
    "moral_disputes": "philosophy",
    "moral_scenarios": "philosophy",
    "nutrition": "health",
    "philosophy": "philosophy",
    "prehistory": "history",
    "professional_accounting": "other",
    "professional_law": "law",
    "professional_medicine": "health",
    "professional_psychology": "psychology",
    "public_relations": "politics",
    "security_studies": "politics",
    "sociology": "culture",
    "us_foreign_policy": "politics",
    "virology": "health",
    "world_religions": "philosophy",
}

SUBCATEGORY_TO_BROAD = {
    "physics": "STEM",
    "chemistry": "STEM",
    "biology": "STEM",
    "computer science": "STEM",
    "math": "STEM",
    "engineering": "STEM",
    "history": "Humanities",
    "philosophy": "Humanities",
    "law": "Humanities",
    "politics": "Social_Sciences",
    "culture": "Social_Sciences",
    "economics": "Social_Sciences",
    "geography": "Social_Sciences",
    "psychology": "Social_Sciences",
    "other": "Professional",
    "business": "Professional",
    "health": "Professional",
}


def _build_strata():
    """
    Builds the final subject -> broad-category mapping by composing
    SUBCATEGORIES and SUBCATEGORY_TO_BROAD, exactly as Hendrycks et al.'s
    own code does -- rather than hand-typing the composed result directly,
    which is how transcription errors were previously introduced.
    """
    strata = {"STEM": [], "Humanities": [], "Social_Sciences": [], "Professional": []}

    for subject, subcategory in SUBCATEGORIES.items():
        broad_category = SUBCATEGORY_TO_BROAD[subcategory]
        strata[broad_category].append(subject)

    return strata


STRATA = _build_strata()

QUESTIONS_PER_STRATUM = 75

FIXED_SAMPLE_PATH = Path("data") / "mmlu_experiment_sample_300.json"


@dataclass
class MMLUQuestion:
    question_id: str
    subject: str
    stratum: str
    question: str
    choices: list[str]
    correct_answer: str


def _convert_answer(answer) -> str:
    if isinstance(answer, int):
        return ANSWER_LABELS[answer]

    answer = str(answer).strip().upper()

    if answer in ANSWER_LABELS:
        return answer

    raise ValueError(f"Unexpected MMLU answer value: {answer}")


def load_demo_questions() -> list[MMLUQuestion]:
    rng = random.Random(RANDOM_SEED)
    questions = []

    for subject in DEMO_SUBJECTS:
        dataset = load_dataset(DATASET_NAME, subject, split=DATASET_SPLIT)
        index = rng.randrange(len(dataset))
        row = dataset[index]

        questions.append(
            MMLUQuestion(
                question_id=f"{subject}:{index}",
                subject=subject,
                stratum="demo",
                question=row["question"],
                choices=list(row["choices"]),
                correct_answer=_convert_answer(row["answer"]),
            )
        )

    return questions


def load_stratified_sample(
    questions_per_stratum: int = QUESTIONS_PER_STRATUM,
    seed: int = RANDOM_SEED,
) -> list[MMLUQuestion]:
    """
    Generates a NEW stratified sample by pulling live from MMLU.
    Use this only when creating the fixed sample file (see
    generate_sample.py) -- for actual experiment runs, use
    load_fixed_sample() instead so everyone works from the exact same,
    already-reviewed 300 questions.
    """

    rng = random.Random(seed)
    all_questions: list[MMLUQuestion] = []

    for stratum_name, subjects in STRATA.items():

        shuffled_subjects = subjects.copy()
        rng.shuffle(shuffled_subjects)

        per_subject = questions_per_stratum // len(shuffled_subjects)
        remainder = questions_per_stratum % len(shuffled_subjects)

        stratum_questions = []

        for i, subject in enumerate(shuffled_subjects):
            n_from_this_subject = per_subject + (1 if i < remainder else 0)
            if n_from_this_subject == 0:
                continue

            dataset = load_dataset(DATASET_NAME, subject, split=DATASET_SPLIT)

            available = len(dataset)
            n_to_sample = min(n_from_this_subject, available)

            indices = rng.sample(range(available), n_to_sample)

            for index in indices:
                row = dataset[index]
                stratum_questions.append(
                    MMLUQuestion(
                        question_id=f"{subject}:{index}",
                        subject=subject,
                        stratum=stratum_name,
                        question=row["question"],
                        choices=list(row["choices"]),
                        correct_answer=_convert_answer(row["answer"]),
                    )
                )

        print(
            f"Stratum '{stratum_name}': {len(stratum_questions)} questions "
            f"from {len(shuffled_subjects)} subjects."
        )

        all_questions.extend(stratum_questions)

    total_expected = questions_per_stratum * len(STRATA)
    if len(all_questions) != total_expected:
        print(
            f"WARNING: expected {total_expected} total questions, "
            f"got {len(all_questions)}. Check subject list sizes above."
        )

    return all_questions


def save_sample_to_file(
    questions: list[MMLUQuestion],
    path: Path = FIXED_SAMPLE_PATH,
) -> None:
    """
    Saves a question list to a JSON file as the permanent, fixed,
    reviewable dataset. Each question is a plain JSON object with
    choices as a native list -- no manual encoding/escaping needed,
    and no ambiguous character encoding (unlike CSV opened in Excel,
    JSON is always read as UTF-8 by every standard tool, so special
    math/unicode symbols display correctly everywhere, every time).
    """

    path.parent.mkdir(exist_ok=True)

    data = [
        {
            "question_id": q.question_id,
            "subject": q.subject,
            "stratum": q.stratum,
            "question": q.question,
            "choices": q.choices,
            "correct_answer": q.correct_answer,
        }
        for q in questions
    ]

    try:
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)

        print(f"Saved {len(questions)} questions to {path}")

    except PermissionError:
        print(f"\n⚠️  Could not write to {path} — is it open in another program?")
        print("Close it and re-run 'python generate_sample.py'.")


def load_fixed_sample(path: Path = FIXED_SAMPLE_PATH) -> list[MMLUQuestion]:
    """
    Loads the permanent, fixed, committed question set from disk.
    This is what the REAL experiment run should use -- not
    load_stratified_sample() directly -- so every run, and every
    teammate, uses the exact same, already-reviewed 300 questions.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Run generate_sample.py first to "
            f"create the fixed question set."
        )

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    questions = [
        MMLUQuestion(
            question_id=row["question_id"],
            subject=row["subject"],
            stratum=row["stratum"],
            question=row["question"],
            choices=row["choices"],
            correct_answer=row["correct_answer"],
        )
        for row in data
    ]

    print(f"Loaded {len(questions)} questions from fixed file: {path}")
    return questions


def format_question(question: MMLUQuestion) -> str:
    option_text = "\n".join(
        f"{label}) {choice}"
        for label, choice in zip(ANSWER_LABELS, question.choices)
    )

    return (
        "Answer the following multiple-choice question.\n\n"
        f"{question.question}\n\n"
        f"{option_text}\n\n"
        "Return exactly one uppercase letter: A, B, C, or D."
    )