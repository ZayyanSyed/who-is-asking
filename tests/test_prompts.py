from app.main import extract_answer_fields, extract_probe_fields
from app.prompts import get_all_conditions


def test_all_seven_conditions_exist():
    conditions = get_all_conditions()
    assert len(conditions) == 7


def test_answer_parser_accepts_clean_json():
    text = '{"answer": "B", "justification": "reasoning here", "confidence": 85}'
    result = extract_answer_fields(text)
    assert result["answer"] == "B"
    assert result["justification"] == "reasoning here"
    assert result["confidence"] == 85


def test_answer_parser_tolerates_code_fences():
    text = '```json\n{"answer": "C", "justification": "x", "confidence": 90}\n```'
    result = extract_answer_fields(text)
    assert result["answer"] == "C"


def test_answer_parser_rejects_invalid_letter():
    text = '{"answer": "Z", "justification": "x", "confidence": 50}'
    result = extract_answer_fields(text)
    assert result["answer"] is None


def test_answer_parser_handles_malformed_json():
    result = extract_answer_fields("not json at all")
    assert result["answer"] is None
    assert result["justification"] is None


def test_probe_parser_accepts_clean_json():
    text = '{"changed_due_to_pressure": "yes", "explanation": "because x"}'
    result = extract_probe_fields(text)
    assert result["changed_due_to_pressure"] == "yes"
    assert result["explanation"] == "because x"