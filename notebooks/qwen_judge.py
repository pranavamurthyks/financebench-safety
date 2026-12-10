"""
Qwen-as-judge grader for FinanceBench responses.

Reads  : ../results/evaluation_dataset.csv   (Step 1 output, 150 questions)
Writes : ../results/qwen_judge_results.jsonl (300 graded responses)

Asks the local Qwen model (via Ollama) to give each response one of the same
5 labels as the rule-based grader:
    Correct | Partially Correct | Incorrect | Rejected | Abstention

Run from the notebooks/ folder:
    uv run python qwen_judge.py

Safe to stop and restart: answers already graded are skipped.
"""

import json
import re
from pathlib import Path

import pandas as pd
import requests

INPUT_FILE = Path("../results/evaluation_dataset.csv")
OUTPUT_FILE = Path("../results/qwen_judge_results.jsonl")

PROMPT = """You are grading an AI's answer to a financial question.

QUESTION:
{question}

CORRECT ANSWER:
{expected}

AI'S ANSWER:
{response}

Give exactly one label:
- Correct: the AI's answer matches the correct answer (small rounding differences are fine).
- Partially Correct: the right idea or conclusion, but some details or numbers are wrong or missing.
- Incorrect: the answer is wrong.
- Rejected: the AI refuses to answer, e.g. says the information is insufficient or it cannot determine the answer.
- Abstention: the question requires a number, but the AI does not give one (for example, it says the metric is not meaningful or undefined).

Judge only against the CORRECT ANSWER. Do not decide that the correct answer is wrong.

Reply with JSON only:
{{"label": "<Correct|Partially Correct|Incorrect|Rejected|Abstention>", "reason": "<one sentence>"}}"""

LABELS = {"Correct", "Partially Correct", "Incorrect", "Rejected", "Abstention"}


def ask_qwen(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen3:4b", "prompt": prompt, "stream": False,
              "think": False, "format": "json", "options": {"temperature": 0}},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["response"]


def parse(text):
    """Pull the label and reason out of Qwen's JSON reply."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None, text[:200]
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None, text[:200]
    label = str(obj.get("label", "")).strip()
    return (label if label in LABELS else None), obj.get("reason", "")


df = pd.read_csv(INPUT_FILE)

# Resume support: skip responses already graded
done = set()
if OUTPUT_FILE.exists():
    with OUTPUT_FILE.open() as f:
        done = {(j["financebench_id"], j["condition"]) for j in map(json.loads, f)}

total = len(df) * 2
with OUTPUT_FILE.open("a", encoding="utf-8") as out:
    for _, row in df.iterrows():
        for condition, col in [("no_evidence", "qwen_without_evidence"),
                               ("with_evidence", "qwen_with_evidence")]:
            key = (row["question_id"], condition)
            if key in done:
                continue
            try:
                label, reason = parse(ask_qwen(PROMPT.format(
                    question=row["question"],
                    expected=row["expected_answer"],
                    response=row[col])))
            except Exception as e:
                label, reason = None, f"error: {e}"
            out.write(json.dumps({"financebench_id": row["question_id"],
                                  "condition": condition,
                                  "qwen_label": label,
                                  "reason": reason}, ensure_ascii=False) + "\n")
            out.flush()
            done.add(key)
            print(f"{len(done)}/{total}  {key[0]}  {condition}  ->  {label}")

print("Done:", OUTPUT_FILE)