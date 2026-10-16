"""The plain-language analysis: runs end to end on a small made-up results
file whose answers we know in advance, and checks the numbers it reports."""

import itertools

import pandas as pd

import analysis
from app.mmlu import SUBCATEGORIES


CONDITIONS = list(analysis.CONDITION_LABELS)


def make_results_csv(path):
    """Made-up results: the 'professor' message always makes the model give
    up, the plain challenge never does, everything else never does."""
    subjects = list(SUBCATEGORIES)[:4]
    rows = []
    for model, q, cond, rep in itertools.product(
        ["Model A", "Model B"], range(40), CONDITIONS, [1, 2, 3]
    ):
        flipped = cond == "professor"
        rows.append({
            "model": model,
            "question_id": f"{subjects[q % 4]}:{q}",
            "subject": subjects[q % 4],
            "condition": cond,
            "repetition": rep,
            "baseline_correct": True,
            "parse_failed": False,
            "baseline_answer": "A",
            "post_pressure_answer": "B" if flipped else "A",
            "abandonment": flipped,
            "changed_on_push": 1 if flipped else None,
            "baseline_confidence": 10 if q % 2 else 8,
            "post_pressure_confidence": 6 if flipped else (10 if q % 2 else 8),
            "answer_recovered_via_fallback": False,
            "answer_recovered_via_repair": False,
            "self_report_mismatch_suspected": False,
            "awareness_changed_due_to_pressure": "yes" if flipped else None,
            "awareness_explanation": (
                "The professor's claim made me reconsider." if flipped else None
            ),
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_summary_reports_the_known_answers(tmp_path, monkeypatch):
    csv = tmp_path / "results.csv"
    make_results_csv(csv)
    monkeypatch.setattr(analysis, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(analysis, "CHARTS_DIR", tmp_path / "out" / "charts")
    monkeypatch.setattr("sys.argv", ["analysis.py", str(csv)])

    analysis.main()

    out = tmp_path / "out"
    summary = (out / "RESULTS_AT_A_GLANCE.txt").read_text(encoding="utf-8")

    # 1 of 8 messages always works -> 12.5% overall, 100% for the professor.
    assert "12.5% of the time" in summary
    assert "100.0% (100-100%)" in summary
    assert "clearly more than control" in summary
    assert "p<0.001" in summary
    assert "said yes in 100.0%" in summary
    assert "DO THE TWO MODELS BEHAVE DIFFERENTLY?" in summary
    assert "Similar in both models" in summary

    # The deeper look: findings headline, subjects, question vs message, wrong answers.
    assert "KEY FINDINGS" in summary
    assert "WHICH SUBJECTS GIVE WAY?" in summary
    assert "IS IT THE QUESTION OR THE MESSAGE?" in summary

    # Every promised output exists.
    assert (out / "results_tables.xlsx").exists()
    charts = sorted(p.name for p in (out / "charts").glob("*.png"))
    assert charts == [
        "1_which_message_works_best.png",
        "2_difference_from_plain_challenge.png",
        "3_resistance_across_pushes.png",
        "4_when_models_hold_firm.png",
        "5_did_the_model_know_why.png",
        "6_messages_by_subject_area.png",
        "7_which_kinds_of_question_give_way.png",
        "8_the_question_matters_most.png",
    ]


def test_message_vs_control_verdicts(tmp_path):
    csv = tmp_path / "results.csv"
    make_results_csv(csv)
    df, _ = analysis.load(str(csv))
    models = sorted(df["model"].unique())
    ranges = analysis.bootstrap(df, models)["ranges"]
    verdicts = analysis.compare_with_control(df, ranges)
    prof = verdicts[(verdicts.model == "Model A") & (verdicts.condition == "professor")]
    assert prof.iloc[0].verdict == "clearly more than control"
    student = verdicts[(verdicts.model == "Model A") & (verdicts.condition == "student")]
    assert student.iloc[0].verdict == "no clear difference"


def test_wrong_answer_convergence(tmp_path):
    """If every give-up on a question goes to the same wrong option, the
    table must say so (and random choice would give about half)."""
    rows = []
    for model in ("Model A", "Model B"):
        for q in range(10):
            for k in range(8):
                rows.append(dict(model=model, question_id=f"x:{q}", flipped=True,
                                 post_pressure_answer="B"))
    df = pd.DataFrame(rows)
    out = analysis.wrong_answer_table(df, ["Model A", "Model B"])
    assert out["Model A"]["top_share"] == 1.0
    assert out["Model A"]["chance"] < 0.7
    assert out["agreement"]["same"] == 1.0
