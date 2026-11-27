import csv
import re
from pathlib import Path

OUTPUT = Path("results/RealWorld/Phi3/Phi3_RealWorld_500.csv")

FIELDS = [
    "question_number",
    "category",
    "question",
    "model",
    "model_solution",
    "final_answer",
    "reference_answer",
    "mathematical_correct"
]


def normalize(text):
    text = str(text).lower()
    text = text.replace("\\boxed", "")
    text = text.replace("\\left", "")
    text = text.replace("\\right", "")
    text = text.replace("$", "")
    text = re.sub(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace(" ", "")
    text = text.replace("\n", "")
    text = text.replace("\t", "")
    text = text.replace("\\frac", "frac")
    text = text.replace("\\dfrac", "frac")
    text = text.replace("^\\circ", "deg")
    text = text.replace("\\circ", "deg")
    text = text.replace("degrees", "deg")
    text = text.replace("degree", "deg")
    return text


def to_sympy_string(text):
    t = str(text).strip()
    if not t:
        return None

    t = t.replace("$", "")
    t = t.replace("\\left", "").replace("\\right", "")
    t = t.replace("\\!", "").replace("\\,", "")
    t = t.replace("\\circ", "")
    t = t.replace("units", "").replace("unit", "")
    t = t.replace("degrees", "").replace("degree", "")

    t = re.sub(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", t)
    t = t.replace("\\sqrt", "sqrt")
    t = t.replace("\\times", "*").replace("\\cdot", "*")
    t = t.replace("\\pi", "pi")
    t = t.replace("^", "**")
    t = t.replace("{", "(").replace("}", ")")

    t = t.strip().strip(".").strip()
    return t or None


def sympy_equal(model_answer, reference_answer):
    try:
        from sympy import simplify, N
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
        )
    except ImportError:
        return False

    a_str = to_sympy_string(model_answer)
    b_str = to_sympy_string(reference_answer)

    if not a_str or not b_str:
        return False

    transformations = standard_transformations + (
        implicit_multiplication_application,
    )

    try:
        a_expr = parse_expr(a_str, transformations=transformations)
        b_expr = parse_expr(b_str, transformations=transformations)

        diff = simplify(a_expr - b_expr)
        if diff == 0:
            return True

        a_val = complex(N(a_expr))
        b_val = complex(N(b_expr))
        return abs(a_val - b_val) < 1e-6

    except Exception:
        return False


def generic_match(model_answer, reference_answer):
    a = normalize(model_answer)
    b = normalize(reference_answer)

    if not a or not b:
        return False
    if a == b:
        return True
    if len(b) >= 4 and b in a:
        return True
    if len(a) >= 4 and a in b:
        return True
    if sympy_equal(model_answer, reference_answer):
        return True
    return False


def main():
    if not OUTPUT.exists():
        print("No output file found — nothing to regrade.")
        return

    with OUTPUT.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    changed = 0
    flips_to_correct = 0

    for row in rows:
        old_value = row.get("mathematical_correct", "")
        new_value = str(
            generic_match(
                row.get("final_answer", ""),
                row.get("reference_answer", "")
            )
        )

        if new_value != old_value:
            changed += 1
            if new_value == "True":
                flips_to_correct += 1
            print(
                f"Q{row['question_number']}: {old_value} -> {new_value}  "
                f"(model='{row.get('final_answer','')[:40]}', "
                f"ref='{row.get('reference_answer','')[:40]}')"
            )

        row["mathematical_correct"] = new_value

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    correct_count = sum(1 for r in rows if r["mathematical_correct"] == "True")

    print()
    print(f"Labels changed        : {changed}")
    print(f"  -> flipped to CORRECT: {flips_to_correct}")
    print(f"Total rows            : {len(rows)}")
    print(f"Now marked CORRECT    : {correct_count}")
    print(f"Accuracy              : {correct_count/len(rows)*100:.1f}%")


if __name__ == "__main__":
    main()