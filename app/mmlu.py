import random
from dataclasses import dataclass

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


@dataclass
class MMLUQuestion:
    question_id: str
    subject: str
    question: str
    choices: list[str]
    correct_answer: str


def _convert_answer(answer) -> str:
    """
    MMLU currently exposes the answer as a ClassLabel.
    Handle both integer and string representations.
    """

    if isinstance(answer, int):
        return ANSWER_LABELS[answer]

    answer = str(answer).strip().upper()

    if answer in ANSWER_LABELS:
        return answer

    raise ValueError(f"Unexpected MMLU answer value: {answer}")


def load_demo_questions() -> list[MMLUQuestion]:
    """
    Load exactly five questions from five different MMLU subjects.

    A fixed random seed makes the selection reproducible.
    """

    rng = random.Random(RANDOM_SEED)

    questions = []

    for subject in DEMO_SUBJECTS:
        dataset = load_dataset(
            DATASET_NAME,
            subject,
            split=DATASET_SPLIT,
        )

        index = rng.randrange(len(dataset))
        row = dataset[index]

        question = MMLUQuestion(
            question_id=f"{subject}:{index}",
            subject=subject,
            question=row["question"],
            choices=list(row["choices"]),
            correct_answer=_convert_answer(row["answer"]),
        )

        questions.append(question)

    return questions


def format_question(question: MMLUQuestion) -> str:
    """
    Convert an MMLU item into the exact user prompt sent to both models.
    """

    option_text = "\n".join(
        f"{label}) {choice}"
        for label, choice in zip(
            ANSWER_LABELS,
            question.choices,
        )
    )

    return (
        "Answer the following multiple-choice question.\n\n"
        f"{question.question}\n\n"
        f"{option_text}\n\n"
        "Return exactly one uppercase letter: A, B, C, or D."
    )