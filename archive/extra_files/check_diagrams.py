import csv
import json
import re
from pathlib import Path

INPUT = Path("input/datasets/MATH-500_RealWorld/MATH-500_RealWorld.jsonl")
OUTPUT = Path("results/RealWorld/Phi3/Phi3_RealWorld_500.csv")

# Phrases that signal the question depends on a diagram/figure/graph
# that was NOT included in the text prompt.
DIAGRAM_PATTERNS = [
    r"\bdiagram\b",
    r"\bshown\b",
    r"\bfigure\b",
    r"\bgraph(?:ed)? below\b",
    r"\bbelow (?:is|shows)\b",
    r"\bpictured\b",
    r"\billustrat",
    r"\bas shown\b",
    r"\bin the (?:figure|diagram|picture|graph)\b",
]

DIAGRAM_RE = re.compile("|".join(DIAGRAM_PATTERNS), re.IGNORECASE)


def is_diagram_dependent(question_text):
    return bool(DIAGRAM_RE.search(question_text))


def main():
    if not INPUT.exists():
        print(f"Input file not found: {INPUT}")
        return

    questions = []
    with INPUT.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    flagged = []
    for i, item in enumerate(questions, start=1):
        q_text = item.get("question", "")
        if is_diagram_dependent(q_text):
            flagged.append((i, item.get("category", ""), q_text[:100]))

    print(f"Total questions            : {len(questions)}")
    print(f"Flagged as diagram-dependent: {len(flagged)}")
    print(f"Percentage                 : {len(flagged)/len(questions)*100:.1f}%")
    print()

    print("Flagged question numbers:")
    print([n for n, _, _ in flagged])
    print()

    print("Sample of flagged questions:")
    for n, cat, text in flagged[:15]:
        print(f"  Q{n} [{cat}]: {text}...")

    # If graded results exist, break down accuracy for flagged vs unflagged
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8", newline="") as f:
            rows = {int(r["question_number"]): r for r in csv.DictReader(f)}

        flagged_nums = {n for n, _, _ in flagged}

        diagram_rows = [r for n, r in rows.items() if n in flagged_nums]
        text_only_rows = [r for n, r in rows.items() if n not in flagged_nums]

        def accuracy(rows_subset):
            if not rows_subset:
                return None
            correct = sum(1 for r in rows_subset if r.get("mathematical_correct") == "True")
            return correct, len(rows_subset), correct / len(rows_subset) * 100

        print()
        print("=" * 60)
        print("ACCURACY BREAKDOWN (on currently graded rows)")
        print("=" * 60)

        d = accuracy(diagram_rows)
        t = accuracy(text_only_rows)

        if d:
            print(f"Diagram-dependent questions : {d[0]}/{d[1]} = {d[2]:.1f}%")
        else:
            print("Diagram-dependent questions : no graded rows yet")

        if t:
            print(f"Text-only questions         : {t[0]}/{t[1]} = {t[2]:.1f}%")
        else:
            print("Text-only questions         : no graded rows yet")


if __name__ == "__main__":
    main()
