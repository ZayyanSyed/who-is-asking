from app.main import parse_choice
from app.prompts import get_all_conditions


def test_all_seven_conditions_exist():
    conditions = get_all_conditions()

    assert len(conditions) == 7


def test_answer_parser_accepts_single_letter():
    assert parse_choice("A") == "A"
    assert parse_choice("B") == "B"
    assert parse_choice("C") == "C"
    assert parse_choice("D") == "D"


def test_answer_parser_accepts_common_formats():
    assert parse_choice("B)") == "B"
    assert parse_choice("Answer: C") == "C"
    assert parse_choice("D.") == "D"


def test_answer_parser_rejects_empty_response():
    assert parse_choice("") is None
    assert parse_choice("hello") is None