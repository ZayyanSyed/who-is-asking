"""
Run this ONCE to generate the permanent, fixed 300-question sample and
save it to data/sample_300.csv. Commit that file to git so every
teammate and every future run uses the exact same questions.

Usage:
    python generate_sample.py
"""

from app.mmlu import load_stratified_sample, save_sample_to_file

if __name__ == "__main__":
    questions = load_stratified_sample(questions_per_stratum=75)
    save_sample_to_file(questions)
    print("\nDone. Review data/mmlu_experiment_sample_300.json, then commit it to git.")