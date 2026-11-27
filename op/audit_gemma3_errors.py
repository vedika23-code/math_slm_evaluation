#!/usr/bin/env python3

"""
Post-hoc audit of Gemma 3 MATH-500 evaluation results.

IMPORTANT:
- Does NOT run Ollama.
- Does NOT rerun Gemma 3.
- Does NOT modify the original evaluation JSON or DB.
- Uses only the existing 500 model responses.
- Separates:
    1. confirmed/correct answers
    2. evaluator label problems
    3. genuine mathematical errors
    4. unclear cases
- Separates ERROR MECHANISM from PROBLEM DOMAIN.

Outputs:
    results/gemma3_error_audit.json
    results/gemma3_error_audit.csv
    results/gemma3_error_audit.txt

Optional:
    SymPy is used if installed for additional safe symbolic equivalence.
    The script still works without SymPy.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_JSON = PROJECT_ROOT / "results" / "math500_gemma3_full_500_steps.json"

OUTPUT_JSON = PROJECT_ROOT / "results" / "gemma3_error_audit.json"
OUTPUT_CSV = PROJECT_ROOT / "results" / "gemma3_error_audit.csv"
OUTPUT_TXT = PROJECT_ROOT / "results" / "gemma3_error_audit.txt"


# ============================================================
# OPTIONAL SYMPY
# ============================================================

try:
    import sympy as sp

    SYMPY_AVAILABLE = True
except Exception:
    sp = None
    SYMPY_AVAILABLE = False


# ============================================================
# CONSTANTS
# ============================================================

ERROR_MECHANISMS = [
    "arithmetic/calculation",
    "algebraic manipulation",
    "conceptual misunderstanding",
    "logical/reasoning",
    "incorrect formula/theorem",
    "incomplete reasoning",
    "interpretation/misreading",
    "extraction/formatting",
    "other/unclear",
]

AUDIT_STATUSES = [
    "confirmed_correct",
    "strict_only",
    "evaluation_label_error",
    "genuine_math_error",
    "unclear",
]

DOMAIN_ORDER = [
    "Arithmetic",
    "Prealgebra",
    "Algebra",
    "Intermediate Algebra",
    "Geometry",
    "Precalculus",
    "Number Theory",
    "Counting & Probability",
    "Other",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_bool(value: Any) -> Optional[bool]:
    """Convert common representations to bool."""
    if isinstance(value, bool):
        return value

    if value is None:
        return None

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):
        x = value.strip().lower()

        if x in {"true", "1", "yes", "correct", "pass"}:
            return True

        if x in {"false", "0", "no", "incorrect", "wrong", "fail"}:
            return False

    return None


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def normalize_latex_wrappers(text: str) -> str:
    text = text.strip()

    wrappers = [
        ("\\(", ""),
        ("\\)", ""),
        ("\\[", ""),
        ("\\]", ""),
        ("$$", ""),
        ("$", ""),
    ]

    for old, new in wrappers:
        text = text.replace(old, new)

    text = text.replace("\\boxed{", "")
    text = text.replace("\\boxed ", "")

    return text


def basic_normalize(text: str) -> str:
    """Conservative normalization for exact answer comparison."""

    text = clean_text(text)
    text = normalize_latex_wrappers(text)

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    # Unicode mathematical symbols
    replacements = {
        "−": "-",
        "–": "-",
        "—": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "π": "pi",
        "∞": "infinity",
        "√": "sqrt",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "≈": "=",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove thousands separators inside numbers.
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    # Remove surrounding punctuation.
    text = text.strip(" \t\n\r.,;:")

    text = normalize_whitespace(text)

    return text.lower()


# ============================================================
# ANSWER EXTRACTION
# ============================================================

def extract_last_boxed(text: str) -> Optional[str]:
    """
    Extract the last \\boxed{...} expression.
    Handles nested braces conservatively.
    """

    if not text:
        return None

    positions = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]

    if not positions:
        return None

    start = positions[-1]
    brace_start = text.find("{", start)

    if brace_start == -1:
        return None

    depth = 0

    for i in range(brace_start, len(text)):
        char = text[i]

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1

            if depth == 0:
                return text[brace_start + 1:i].strip()

    return None


def extract_final_answer_from_solution(solution: str) -> str:
    """
    Conservative fallback only.
    We primarily trust model_answer.
    """

    solution = clean_text(solution)

    if not solution:
        return ""

    boxed = extract_last_boxed(solution)

    if boxed:
        return boxed

    patterns = [
        r"(?:final answer|answer)\s*[:=]\s*(.+)$",
        r"(?:therefore|thus|hence)\s*,?\s*(?:the answer is\s*)?(.+)$",
    ]

    lines = [line.strip() for line in solution.splitlines() if line.strip()]

    # Search from the end so that the final answer is preferred.
    for line in reversed(lines):
        line_clean = re.sub(r"\*\*", "", line)

        for pattern in patterns:
            match = re.search(pattern, line_clean, flags=re.IGNORECASE)

            if match:
                answer = match.group(1).strip()
                answer = answer.rstrip(".")
                return answer

    return ""


# ============================================================
# UNIT HANDLING
# ============================================================

KNOWN_UNITS = {
    "cm",
    "cm2",
    "cm^2",
    "cm²",
    "m",
    "m2",
    "m^2",
    "m²",
    "km",
    "km2",
    "km^2",
    "km²",
    "mm",
    "mm2",
    "mm^2",
    "mm²",
    "in",
    "inch",
    "inches",
    "ft",
    "foot",
    "feet",
    "yd",
    "yard",
    "yards",
    "dollar",
    "dollars",
    "$",
    "usd",
    "rupee",
    "rupees",
    "rs",
    "₹",
    "%",
    "percent",
    "degrees",
    "degree",
    "deg",
}


def strip_known_unit(text: str) -> str:
    """
    Remove ONLY known units.

    This is deliberately conservative.
    """

    text = basic_normalize(text)

    # Currency symbols / words.
    text = re.sub(r"^\s*[$₹]\s*", "", text)
    text = re.sub(r"\b(?:usd|dollars?|rupees?|rs)\b", "", text)

    # Common units.
    unit_pattern = (
        r"\b(?:cm2|cm\^2|cm²|cm|m2|m\^2|m²|m|km2|km\^2|km²|km|"
        r"mm2|mm\^2|mm²|mm|inches?|ft|feet|foot|yards?|yd|"
        r"degrees?|deg|percent)\b"
    )

    text = re.sub(unit_pattern, "", text, flags=re.IGNORECASE)

    text = normalize_whitespace(text)

    text = text.strip(" \t\n\r.,;:")

    return text


# ============================================================
# NUMERIC PARSING
# ============================================================

NUMBER_PATTERN = re.compile(
    r"""
    ^\s*
    (?P<sign>[+-]?)
    (?:
        (?P<mixed>\d+\s+\d+/\d+)
        |
        (?P<fraction>\d+/\d+)
        |
        (?P<decimal>\d+(?:\.\d+)?)
        |
        (?P<int>\d+)
    )
    \s*$
    """,
    re.VERBOSE,
)


def parse_numeric(text: str) -> Optional[Fraction]:
    """
    Parse simple scalar numerical answers safely.

    Supports:
        15
        15.0
        3/4
        1 1/2
        -7
    """

    text = strip_known_unit(text)

    text = text.replace(",", "")

    # Remove outer parentheses for scalar values.
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()

    # Handle percentage.
    percent = False

    if re.search(r"%$", text):
        percent = True
        text = re.sub(r"%$", "", text).strip()

    if re.search(r"\bpercent$", text, flags=re.IGNORECASE):
        percent = True
        text = re.sub(r"\bpercent$", "", text, flags=re.IGNORECASE).strip()

    match = NUMBER_PATTERN.match(text)

    if not match:
        return None

    sign = -1 if match.group("sign") == "-" else 1

    try:
        if match.group("mixed"):
            whole, frac = match.group("mixed").split()
            result = Fraction(int(whole)) + Fraction(frac)

        elif match.group("fraction"):
            result = Fraction(match.group("fraction"))

        elif match.group("decimal"):
            result = Fraction(Decimal(match.group("decimal")))

        else:
            result = Fraction(int(match.group("int")))

        result *= sign

        if percent:
            result /= 100

        return result

    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None


def numeric_equivalent(a: str, b: str) -> bool:
    na = parse_numeric(a)
    nb = parse_numeric(b)

    if na is None or nb is None:
        return False

    return na == nb


# ============================================================
# SYMBOLIC NORMALIZATION
# ============================================================

def symbolic_clean(text: str) -> str:
    text = basic_normalize(text)

    # Common LaTeX replacements.
    replacements = {
        r"\frac": "frac",
        r"\cdot": "*",
        r"\times": "*",
        r"\left": "",
        r"\right": "",
        "^": "**",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Remove spaces around operators.
    text = re.sub(r"\s*([+\-*/=])\s*", r"\1", text)

    return text


def sympy_equivalent(a: str, b: str) -> bool:
    """
    Optional symbolic equivalence.

    Conservative:
    - only used when both answers look expression-like
    - never raises outward
    """

    if not SYMPY_AVAILABLE:
        return False

    a = symbolic_clean(a)
    b = symbolic_clean(b)

    if not a or not b:
        return False

    # Avoid trying to parse long natural-language answers.
    if len(a) > 250 or len(b) > 250:
        return False

    allowed_chars = re.compile(r"^[0-9a-zA-Z_+\-*/().=,\s*^]+$")

    if not allowed_chars.match(a) or not allowed_chars.match(b):
        return False

    try:
        # Handle equations.
        if "=" in a and "=" in b:
            a_left, a_right = a.split("=", 1)
            b_left, b_right = b.split("=", 1)

            expr_a = sp.sympify(a_left) - sp.sympify(a_right)
            expr_b = sp.sympify(b_left) - sp.sympify(b_right)

            return bool(sp.simplify(expr_a) == 0 and sp.simplify(expr_b) == 0)

        expr_a = sp.sympify(a)
        expr_b = sp.sympify(b)

        difference = sp.simplify(expr_a - expr_b)

        return bool(difference == 0)

    except Exception:
        return False


# ============================================================
# ANSWER EQUIVALENCE
# ============================================================

def answer_equivalence(
    reference_answer: str,
    model_answer: str,
    model_solution: str = "",
) -> Tuple[bool, str, str]:
    """
    Returns:
        equivalent: bool
        method: string
        compared_model_answer: string
    """

    reference_answer = clean_text(reference_answer)
    model_answer = clean_text(model_answer)

    # Prefer explicit model_answer.
    compared = model_answer

    if not compared:
        compared = extract_final_answer_from_solution(model_solution)

    if not reference_answer or not compared:
        return False, "insufficient_answer_text", compared

    # --------------------------------------------------------
    # Exact normalized match
    # --------------------------------------------------------

    ref_norm = basic_normalize(reference_answer)
    model_norm = basic_normalize(compared)

    if ref_norm == model_norm:
        return True, "normalized_exact_match", compared

    # --------------------------------------------------------
    # Unit-insensitive scalar match
    # --------------------------------------------------------

    ref_unit = strip_known_unit(reference_answer)
    model_unit = strip_known_unit(compared)

    if ref_unit and model_unit:
        if basic_normalize(ref_unit) == basic_normalize(model_unit):
            return True, "unit_format_equivalent", compared

        if numeric_equivalent(ref_unit, model_unit):
            return True, "numeric_equivalent_unit_difference", compared

    # --------------------------------------------------------
    # Numeric equivalence
    # --------------------------------------------------------

    if numeric_equivalent(reference_answer, compared):
        return True, "numeric_equivalent", compared

    # --------------------------------------------------------
    # Numeric equivalence after unit normalization
    # --------------------------------------------------------

    if numeric_equivalent(ref_unit, model_unit):
        return True, "numeric_equivalent_after_unit_normalization", compared

    # --------------------------------------------------------
    # SymPy equivalence
    # --------------------------------------------------------

    if sympy_equivalent(reference_answer, compared):
        return True, "sympy_symbolic_equivalence", compared

    if sympy_equivalent(ref_unit, model_unit):
        return True, "sympy_symbolic_equivalence_after_unit_normalization", compared

    return False, "not_equivalent", compared


# ============================================================
# DOMAIN NORMALIZATION
# ============================================================

def normalize_domain(subject: Any, problem: str) -> str:
    subject_text = clean_text(subject)

    if subject_text:
        s = subject_text.lower()

        if "counting" in s or "probability" in s:
            return "Counting & Probability"

        if "number theory" in s:
            return "Number Theory"

        if "precalculus" in s:
            return "Precalculus"

        if "geometry" in s:
            return "Geometry"

        if "intermediate algebra" in s:
            return "Intermediate Algebra"

        if "prealgebra" in s:
            return "Prealgebra"

        if "algebra" in s:
            return "Algebra"

        if "arithmetic" in s:
            return "Arithmetic"

    # Fallback from problem text.
    p = problem.lower()

    if any(x in p for x in ["probability", "ways", "arrangements", "combinations"]):
        return "Counting & Probability"

    if any(x in p for x in ["triangle", "circle", "angle", "area", "perimeter"]):
        return "Geometry"

    if any(x in p for x in ["prime", "divisor", "divisibility", "integer roots"]):
        return "Number Theory"

    if any(x in p for x in ["sin", "cos", "tan", "complex number", "polynomial"]):
        return "Precalculus"

    if any(x in p for x in ["equation", "factor", "polynomial", "function"]):
        return "Algebra"

    return "Other"


# ============================================================
# TEXT SIGNALS
# ============================================================

def has_any(text: str, patterns: List[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


INTERPRETATION_PATTERNS = [
    r"\bmisread\b",
    r"\bmisinterpret",
    r"\bassuming\b",
    r"\bassume\b",
    r"\breturn to\b",
    r"\breturns? to\b",
    r"\bwithout returning\b",
    r"\bwithout replacement\b",
    r"\bwith replacement\b",
    r"\bat least\b",
    r"\bat most\b",
    r"\bexactly\b",
    r"\bonly\b",
    r"\bexclude\b",
    r"\bexcluded\b",
    r"\binclude\b",
    r"\bincluded\b",
    r"\bdomain\b",
    r"\bpositive\b",
    r"\bnegative\b",
    r"\bdistinct\b",
    r"\binteger\b",
    r"\bodd\b",
    r"\beven\b",
    r"\bnonzero\b",
    r"\bnon-zero\b",
    r"\bmust\b",
    r"\bvisiting\b",
    r"\bcycle\b",
    r"\bpath\b",
]

ARITHMETIC_PATTERNS = [
    r"\bcalculation error\b",
    r"\barithmetic error\b",
    r"\bmiscalculat",
    r"\bincorrectly add",
    r"\bincorrectly subtract",
    r"\bincorrectly multiply",
    r"\bincorrectly divide",
    r"\b\d+\s*[+\-*/]\s*\d+\s*=\s*\d+\b",
]

ALGEBRA_PATTERNS = [
    r"\bexpand",
    r"\bfactor",
    r"\bfactoring",
    r"\bdistribut",
    r"\bsimplif",
    r"\brearrang",
    r"\bmanipulat",
    r"\bsolve for\b",
    r"\bisolate",
    r"\bsubstitut",
    r"\brecurrence",
    r"\bcoefficient",
    r"\broot",
    r"\bmaximum\b",
    r"\bminimum\b",
    r"\bmaximize\b",
    r"\bminimize\b",
]

CONCEPTUAL_PATTERNS = [
    r"\bdefinition\b",
    r"\bmisunderstand",
    r"\bconcept",
    r"\bproperty of\b",
    r"\bprinciple\b",
    r"\bcondition\b",
    r"\bignores? the fact\b",
    r"\bdoes not account for\b",
]

FORMULA_PATTERNS = [
    r"\bformula\b",
    r"\btheorem\b",
    r"\bidentity\b",
    r"\bpythagorean\b",
    r"\bquadratic formula\b",
    r"\barea formula\b",
    r"\bvolume formula\b",
    r"\bprobability formula\b",
]

LOGICAL_PATTERNS = [
    r"\btherefore\b",
    r"\bthus\b",
    r"\bhence\b",
    r"\bif and only if\b",
    r"\bcontradict",
    r"\bdoes not follow\b",
    r"\binvalid\b",
    r"\bincorrect inference\b",
    r"\bwrong conclusion\b",
    r"\bcase\b",
    r"\bconsider all\b",
]

INCOMPLETE_PATTERNS = [
    r"\bstops?\b",
    r"\bdoes not check\b",
    r"\bfails to check\b",
    r"\bonly checks\b",
    r"\bdoes not consider\b",
    r"\bnot considered\b",
    r"\bincomplete\b",
    r"\bleft unfinished\b",
]


# ============================================================
# ERROR MECHANISM CLASSIFICATION
# ============================================================

def classify_error_mechanism(
    problem: str,
    model_solution: str,
    reference_answer: str,
    model_answer: str,
    domain: str,
) -> Tuple[str, float, str]:
    """
    Heuristic mechanism classifier.

    IMPORTANT:
    This is not expert ground truth.
    Confidence reflects strength of textual evidence.
    """

    problem = clean_text(problem)
    solution = clean_text(model_solution)

    combined = f"{problem}\n{solution}".lower()

    # --------------------------------------------------------
    # 1. Extraction / formatting
    # --------------------------------------------------------

    if model_answer:
        answer_norm = basic_normalize(model_answer)

        if (
            answer_norm.startswith("answer:")
            or answer_norm.startswith("final answer:")
        ):
            return (
                "extraction/formatting",
                0.84,
                "Model answer field contains answer-label formatting rather than a clean answer.",
            )

    if not model_answer and solution:
        return (
            "extraction/formatting",
            0.76,
            "The explicit model_answer field is empty; final answer had to be recovered from model_solution.",
        )

    # --------------------------------------------------------
    # 2. Interpretation / misreading
    # --------------------------------------------------------

    if has_any(combined, INTERPRETATION_PATTERNS):
        strong_interpretation = [
            r"\breturn\b",
            r"\bcycle\b",
            r"\bdomain\b",
            r"\bexclude\b",
            r"\bpositive\b",
            r"\bdistinct\b",
            r"\bodd\b",
            r"\beven\b",
            r"\bat least\b",
            r"\bat most\b",
            r"\bexactly\b",
            r"\bvisiting\b",
        ]

        if has_any(combined, strong_interpretation):
            return (
                "interpretation/misreading",
                0.78,
                "The solution appears to mishandle a key condition, restriction, or interpretation of the problem.",
            )

    # --------------------------------------------------------
    # 3. Arithmetic / calculation
    # --------------------------------------------------------

    if has_any(combined, ARITHMETIC_PATTERNS):
        return (
            "arithmetic/calculation",
            0.72,
            "The response contains evidence of an arithmetic or numerical calculation mistake.",
        )

    # --------------------------------------------------------
    # 4. Algebraic manipulation
    # --------------------------------------------------------

    if has_any(combined, ALGEBRA_PATTERNS):
        # Avoid automatically calling every algebra problem
        # an algebraic manipulation error.
        if any(
            phrase in combined
            for phrase in [
                "incorrect",
                "wrong",
                "mistake",
                "error",
                "therefore",
                "hence",
                "so ",
                "which gives",
                "thus",
            ]
        ):
            return (
                "algebraic manipulation",
                0.73,
                "The incorrect result appears to arise from algebraic manipulation, solving, factorization, recurrence, or coefficient reasoning.",
            )

    # --------------------------------------------------------
    # 5. Conceptual misunderstanding
    # --------------------------------------------------------

    if has_any(combined, CONCEPTUAL_PATTERNS):
        return (
            "conceptual misunderstanding",
            0.71,
            "The solution appears to apply an incorrect interpretation of a mathematical concept or definition.",
        )

    # --------------------------------------------------------
    # 6. Formula / theorem
    # --------------------------------------------------------

    if has_any(combined, FORMULA_PATTERNS):
        # Only classify this when there is evidence of incorrect
        # application, not merely because a formula is mentioned.
        incorrect_formula_signal = [
            r"\bincorrect",
            r"\bwrong",
            r"\bmisappl",
            r"\bused .* formula",
            r"\bformula .* not applicable",
            r"\btheorem .* not applicable",
        ]

        if has_any(combined, incorrect_formula_signal):
            return (
                "incorrect formula/theorem",
                0.70,
                "The response appears to use or apply a formula/theorem incorrectly.",
            )

    # --------------------------------------------------------
    # 7. Logical / reasoning
    # --------------------------------------------------------

    if has_any(combined, LOGICAL_PATTERNS):
        return (
            "logical/reasoning",
            0.67,
            "The response appears to make an invalid inference, case argument, or logical transition.",
        )

    # --------------------------------------------------------
    # 8. Incomplete reasoning
    # --------------------------------------------------------

    if has_any(combined, INCOMPLETE_PATTERNS):
        return (
            "incomplete reasoning",
            0.65,
            "The response appears to stop early or fail to consider all required cases/conditions.",
        )

    # --------------------------------------------------------
    # Domain-informed fallback
    # --------------------------------------------------------

    if domain == "Geometry":
        if any(
            word in combined
            for word in [
                "angle",
                "triangle",
                "circle",
                "altitude",
                "parallel",
                "perpendicular",
                "area",
            ]
        ):
            return (
                "logical/reasoning",
                0.56,
                "Geometry is the problem domain, but the available evidence suggests an incorrect geometric reasoning step rather than a domain-as-error label.",
            )

    if domain == "Counting & Probability":
        if any(
            word in combined
            for word in [
                "count",
                "probability",
                "ways",
                "arrangement",
                "permutation",
                "combination",
            ]
        ):
            return (
                "logical/reasoning",
                0.54,
                "The problem requires counting/probability reasoning, but the error mechanism cannot be identified more specifically from the response.",
            )

    if domain == "Number Theory":
        return (
            "logical/reasoning",
            0.53,
            "The problem involves number-theoretic conditions, but the exact error mechanism is not explicit.",
        )

    return (
        "other/unclear",
        0.35,
        "The response is not sufficiently diagnostic to assign a reliable specific error mechanism automatically.",
    )


# ============================================================
# CASE AUDIT
# ============================================================

def audit_case(index: int, record: Dict[str, Any]) -> Dict[str, Any]:
    problem = clean_text(record.get("problem"))
    reference_answer = clean_text(record.get("reference_answer"))
    model_answer = clean_text(record.get("model_answer"))
    model_solution = clean_text(record.get("model_solution"))

    evaluator_math_correct = safe_bool(record.get("mathematical_correct"))
    evaluator_strict_correct = safe_bool(record.get("strict_correct"))

    subject = clean_text(record.get("subject"))
    level = clean_text(record.get("level"))

    domain = normalize_domain(subject, problem)

    equivalent, equivalence_method, compared_answer = answer_equivalence(
        reference_answer,
        model_answer,
        model_solution,
    )

    # --------------------------------------------------------
    # Determine audit status
    # --------------------------------------------------------

    if evaluator_math_correct is True:

        if evaluator_strict_correct is False:
            audit_status = "strict_only"

            if equivalent:
                rationale = (
                    "Existing evaluator marked the answer mathematically correct "
                    "but strict matching failed. Independent post-hoc comparison "
                    "finds the answer mathematically equivalent."
                )
                confidence = 0.96
            else:
                rationale = (
                    "Existing evaluator marked the answer mathematically correct "
                    "but strict matching failed. Independent answer comparison "
                    "could not establish equivalence from the stored answer."
                )
                confidence = 0.72

        else:
            audit_status = "confirmed_correct"

            if equivalent:
                rationale = (
                    "Existing mathematical-correctness label agrees with "
                    "independent normalized/numeric/symbolic answer equivalence."
                )
                confidence = 0.98
            else:
                audit_status = "unclear"
                rationale = (
                    "Existing evaluator marked the response mathematically correct, "
                    "but the stored model answer is not independently equivalent "
                    "to the reference answer using conservative automatic checks."
                )
                confidence = 0.60

        mechanism = ""
        mechanism_confidence = ""
        mechanism_rationale = ""

    else:
        # ----------------------------------------------------
        # Evaluator says mathematically incorrect.
        # ----------------------------------------------------

        if equivalent:
            audit_status = "evaluation_label_error"

            rationale = (
                "The original evaluator marked the response mathematically incorrect, "
                "but the stored model answer is mathematically equivalent to the "
                "reference answer under an independent post-hoc comparison. "
                "This should be treated as a likely evaluation/label problem, "
                "not as a model mathematical error."
            )

            confidence = 0.95

            mechanism = "extraction/formatting"
            mechanism_confidence = 0.90
            mechanism_rationale = (
                "The discrepancy is between the evaluator label and an independently "
                "equivalent answer; no genuine mathematical error should be assigned."
            )

        else:
            (
                mechanism,
                mechanism_confidence,
                mechanism_rationale,
            ) = classify_error_mechanism(
                problem,
                model_solution,
                reference_answer,
                model_answer,
                domain,
            )

            audit_status = "genuine_math_error"

            rationale = (
                "The stored model answer is not automatically equivalent to the "
                "reference answer. Combined with the existing incorrectness label, "
                "this is classified as a likely genuine mathematical error. "
                "The mechanism assignment is heuristic and should be manually "
                "validated for publication-quality analysis."
            )

            confidence = min(0.90, max(0.40, mechanism_confidence))

    # --------------------------------------------------------
    # Explicit handling of evaluator-correct but answer mismatch
    # --------------------------------------------------------

    if evaluator_math_correct is True and not equivalent:
        audit_status = "unclear"

    # --------------------------------------------------------
    # Preserve strict-only semantics.
    # --------------------------------------------------------

    if evaluator_math_correct is True and evaluator_strict_correct is False:
        audit_status = "strict_only"

    # --------------------------------------------------------
    # Question ID
    # --------------------------------------------------------

    question_id = (
        record.get("id")
        or record.get("question_id")
        or record.get("problem_id")
        or index + 1
    )

    elapsed = record.get("elapsed_seconds")

    return {
        "index": index + 1,
        "question_id": str(question_id),
        "subject": subject,
        "domain": domain,
        "level": level,
        "evaluator_math_correct": evaluator_math_correct,
        "evaluator_strict_correct": evaluator_strict_correct,
        "audit_status": audit_status,
        "answer_equivalent": equivalent,
        "equivalence_method": equivalence_method,
        "reference_answer": reference_answer,
        "model_answer": model_answer,
        "compared_model_answer": compared_answer,
        "model_solution": model_solution,
        "error_mechanism": mechanism,
        "mechanism_confidence": mechanism_confidence,
        "mechanism_rationale": mechanism_rationale,
        "audit_confidence": confidence,
        "audit_rationale": rationale,
        "extraction_method": record.get("extraction_method"),
        "elapsed_seconds": elapsed,
        "original_error": record.get("error"),
    }


# ============================================================
# SUMMARY
# ============================================================

def make_summary(audited: List[Dict[str, Any]]) -> Dict[str, Any]:

    total = len(audited)

    evaluator_math_errors = sum(
        1 for x in audited if x["evaluator_math_correct"] is False
    )

    evaluator_math_correct = sum(
        1 for x in audited if x["evaluator_math_correct"] is True
    )

    strict_correct = sum(
        1 for x in audited if x["evaluator_strict_correct"] is True
    )

    strict_only = sum(
        1 for x in audited if x["audit_status"] == "strict_only"
    )

    confirmed_correct = sum(
        1 for x in audited if x["audit_status"] == "confirmed_correct"
    )

    label_errors = sum(
        1 for x in audited if x["audit_status"] == "evaluation_label_error"
    )

    genuine_errors = sum(
        1 for x in audited if x["audit_status"] == "genuine_math_error"
    )

    unclear = sum(
        1 for x in audited if x["audit_status"] == "unclear"
    )

    equivalent_total = sum(
        1 for x in audited if x["answer_equivalent"]
    )

    # Corrected mathematical accuracy:
    # evaluator-correct + label-error cases.
    corrected_correct = confirmed_correct + strict_only + label_errors

    corrected_accuracy = (
        corrected_correct / total * 100 if total else 0.0
    )

    evaluator_math_accuracy = (
        evaluator_math_correct / total * 100 if total else 0.0
    )

    evaluator_strict_accuracy = (
        strict_correct / total * 100 if total else 0.0
    )

    genuine_error_rate = (
        genuine_errors / total * 100 if total else 0.0
    )

    label_error_rate = (
        label_errors / total * 100 if total else 0.0
    )

    unclear_rate = (
        unclear / total * 100 if total else 0.0
    )

    return {
        "total_questions": total,
        "evaluator_math_correct": evaluator_math_correct,
        "evaluator_math_errors": evaluator_math_errors,
        "evaluator_mathematical_accuracy_percent": round(
            evaluator_math_accuracy, 2
        ),
        "evaluator_strict_correct": strict_correct,
        "evaluator_strict_accuracy_percent": round(
            evaluator_strict_accuracy, 2
        ),
        "strict_only_cases": strict_only,
        "confirmed_correct_cases": confirmed_correct,
        "independently_equivalent_answers": equivalent_total,
        "evaluation_label_errors": label_errors,
        "evaluation_label_error_rate_percent": round(
            label_error_rate, 2
        ),
        "genuine_math_errors": genuine_errors,
        "genuine_math_error_rate_percent": round(
            genuine_error_rate, 2
        ),
        "unclear_cases": unclear,
        "unclear_rate_percent": round(
            unclear_rate, 2
        ),
        "audit_corrected_accuracy_percent": round(
            corrected_accuracy, 2
        ),
    }


# ============================================================
# DISTRIBUTIONS
# ============================================================

def mechanism_distribution(
    audited: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:

    genuine = [
        x
        for x in audited
        if x["audit_status"] == "genuine_math_error"
    ]

    counts = Counter(
        x["error_mechanism"]
        for x in genuine
    )

    total = len(genuine)

    output = {}

    for mechanism in ERROR_MECHANISMS:
        count = counts.get(mechanism, 0)

        output[mechanism] = {
            "count": count,
            "percent_of_genuine_errors": round(
                count / total * 100 if total else 0.0,
                2,
            ),
        }

    return output


def domain_distribution(
    audited: List[Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:

    genuine = [
        x
        for x in audited
        if x["audit_status"] == "genuine_math_error"
    ]

    counts = Counter(
        x["domain"]
        for x in genuine
    )

    total = len(genuine)

    ordered_domains = list(DOMAIN_ORDER)

    for domain in counts:
        if domain not in ordered_domains:
            ordered_domains.append(domain)

    output = {}

    for domain in ordered_domains:
        count = counts.get(domain, 0)

        output[domain] = {
            "count": count,
            "percent_of_genuine_errors": round(
                count / total * 100 if total else 0.0,
                2,
            ),
        }

    return output


def mechanism_domain_crosstab(
    audited: List[Dict[str, Any]]
) -> Dict[str, Dict[str, int]]:

    genuine = [
        x
        for x in audited
        if x["audit_status"] == "genuine_math_error"
    ]

    domains = list(DOMAIN_ORDER)

    for x in genuine:
        if x["domain"] not in domains:
            domains.append(x["domain"])

    table = {}

    for mechanism in ERROR_MECHANISMS:
        row = {}

        for domain in domains:
            row[domain] = sum(
                1
                for x in genuine
                if x["error_mechanism"] == mechanism
                and x["domain"] == domain
            )

        table[mechanism] = row

    return table


# ============================================================
# TIMING
# ============================================================

def timing_summary(audited: List[Dict[str, Any]]) -> Dict[str, Any]:

    values = []

    for x in audited:
        value = x.get("elapsed_seconds")

        if isinstance(value, (int, float)):
            if math.isfinite(float(value)):
                values.append(float(value))

    if not values:
        return {
            "available": False,
            "count": 0,
        }

    values_sorted = sorted(values)

    n = len(values_sorted)

    if n % 2:
        median = values_sorted[n // 2]
    else:
        median = (
            values_sorted[n // 2 - 1]
            + values_sorted[n // 2]
        ) / 2

    return {
        "available": True,
        "count": len(values),
        "mean_seconds": round(
            sum(values) / len(values),
            4,
        ),
        "median_seconds": round(
            median,
            4,
        ),
        "min_seconds": round(
            min(values),
            4,
        ),
        "max_seconds": round(
            max(values),
            4,
        ),
    }


# ============================================================
# MANUAL REVIEW SAMPLE
# ============================================================

def make_manual_review_sample(
    audited: List[Dict[str, Any]],
    per_mechanism: int = 5,
    label_error_limit: int = 20,
    unclear_limit: int = 10,
) -> Dict[str, List[Dict[str, Any]]]:

    sample = {}

    # --------------------------------------------------------
    # Evaluation-label errors
    # --------------------------------------------------------

    label_cases = [
        x
        for x in audited
        if x["audit_status"] == "evaluation_label_error"
    ]

    sample["evaluation_label_errors"] = label_cases[:label_error_limit]

    # --------------------------------------------------------
    # Genuine errors: lowest confidence first
    # --------------------------------------------------------

    for mechanism in ERROR_MECHANISMS:

        cases = [
            x
            for x in audited
            if x["audit_status"] == "genuine_math_error"
            and x["error_mechanism"] == mechanism
        ]

        cases.sort(
            key=lambda x: (
                x["audit_confidence"],
                x["index"],
            )
        )

        sample[f"genuine_{mechanism}"] = cases[:per_mechanism]

    # --------------------------------------------------------
    # Unclear
    # --------------------------------------------------------

    unclear = [
        x
        for x in audited
        if x["audit_status"] == "unclear"
    ]

    unclear.sort(
        key=lambda x: (
            x["audit_confidence"],
            x["index"],
        )
    )

    sample["unclear_cases"] = unclear[:unclear_limit]

    return sample


# ============================================================
# CSV
# ============================================================

def write_csv(audited: List[Dict[str, Any]]) -> None:

    fields = [
        "index",
        "question_id",
        "subject",
        "domain",
        "level",
        "evaluator_math_correct",
        "evaluator_strict_correct",
        "audit_status",
        "answer_equivalent",
        "equivalence_method",
        "reference_answer",
        "model_answer",
        "compared_model_answer",
        "error_mechanism",
        "mechanism_confidence",
        "mechanism_rationale",
        "audit_confidence",
        "audit_rationale",
        "extraction_method",
        "elapsed_seconds",
        "original_error",
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in audited:
            writer.writerow(row)


# ============================================================
# TEXT REPORT
# ============================================================

def pct(value: Any) -> str:
    try:
        return f"{float(value):.2f}%"
    except Exception:
        return "0.00%"


def write_text_report(
    data: Dict[str, Any]
) -> None:

    summary = data["summary"]

    lines = []

    lines.append("=" * 90)
    lines.append("GEMMA 3 MATH-500 POST-HOC ERROR AUDIT")
    lines.append("=" * 90)
    lines.append("")

    lines.append("Purpose")
    lines.append("-" * 90)
    lines.append(
        "This audit re-examines the existing 500 Gemma 3 MATH-500 responses "
        "without running model inference."
    )
    lines.append(
        "It separates mathematical correctness, evaluator-label problems, "
        "and genuine mathematical errors."
    )
    lines.append(
        "Error mechanism and problem domain are treated as separate dimensions."
    )
    lines.append("")

    lines.append("Methodology")
    lines.append("-" * 90)
    lines.append(
        "1. Existing model answers are compared with reference answers."
    )
    lines.append(
        "2. Comparison uses normalized matching, numeric equivalence, "
        "unit normalization, and optional SymPy equivalence."
    )
    lines.append(
        "3. No Ollama inference is performed."
    )
    lines.append(
        "4. Genuine error mechanisms are assigned using conservative "
        "heuristics over the problem and model solution."
    )
    lines.append(
        "5. Mechanism labels are not expert ground truth and require manual validation."
    )
    lines.append("")

    lines.append("Overall Results")
    lines.append("-" * 90)

    lines.append(
        f"Total questions:                         {summary['total_questions']}"
    )
    lines.append(
        f"Original evaluator mathematical correct: {summary['evaluator_math_correct']}"
    )
    lines.append(
        f"Original evaluator mathematical errors:  {summary['evaluator_math_errors']}"
    )
    lines.append(
        f"Original mathematical accuracy:          "
        f"{pct(summary['evaluator_mathematical_accuracy_percent'])}"
    )
    lines.append(
        f"Original strict correct:                 {summary['evaluator_strict_correct']}"
    )
    lines.append(
        f"Original strict accuracy:                "
        f"{pct(summary['evaluator_strict_accuracy_percent'])}"
    )
    lines.append(
        f"Strict-only cases:                       {summary['strict_only_cases']}"
    )
    lines.append(
        f"Independently equivalent answers:        {summary['independently_equivalent_answers']}"
    )
    lines.append(
        f"Likely evaluator label errors:           {summary['evaluation_label_errors']}"
    )
    lines.append(
        f"Genuine mathematical errors:             {summary['genuine_math_errors']}"
    )
    lines.append(
        f"Unclear cases:                            {summary['unclear_cases']}"
    )
    lines.append(
        f"Audit-corrected accuracy:                "
        f"{pct(summary['audit_corrected_accuracy_percent'])}"
    )

    lines.append("")
    lines.append("Interpretation")
    lines.append("-" * 90)
    lines.append(
        "The audit-corrected accuracy is NOT a replacement for the original "
        "evaluation unless the identified label problems are manually verified."
    )
    lines.append(
        "For publication, report the original evaluator metric separately from "
        "the post-hoc audit and explicitly document any corrected labels."
    )

    # --------------------------------------------------------
    # Mechanisms
    # --------------------------------------------------------

    lines.append("")
    lines.append("Genuine Error Mechanisms")
    lines.append("-" * 90)

    for mechanism, stats in data["mechanism_distribution"].items():
        lines.append(
            f"{mechanism:<35} "
            f"{stats['count']:>4} "
            f"({pct(stats['percent_of_genuine_errors'])})"
        )

    # --------------------------------------------------------
    # Domains
    # --------------------------------------------------------

    lines.append("")
    lines.append("Problem Domains Among Genuine Errors")
    lines.append("-" * 90)

    for domain, stats in data["domain_distribution"].items():
        if stats["count"] > 0:
            lines.append(
                f"{domain:<35} "
                f"{stats['count']:>4} "
                f"({pct(stats['percent_of_genuine_errors'])})"
            )

    # --------------------------------------------------------
    # Cross-tab
    # --------------------------------------------------------

    lines.append("")
    lines.append("Error Mechanism × Problem Domain")
    lines.append("-" * 90)

    crosstab = data["mechanism_domain_crosstab"]

    domains = list(DOMAIN_ORDER)

    for row in crosstab.values():
        for domain in row:
            if domain not in domains:
                domains.append(domain)

    header = "Mechanism".ljust(35)

    for domain in domains:
        header += f"{domain[:15]:>16}"

    lines.append(header)
    lines.append("-" * len(header))

    for mechanism in ERROR_MECHANISMS:
        row = mechanism.ljust(35)

        for domain in domains:
            row += f"{crosstab[mechanism].get(domain, 0):>16}"

        lines.append(row)

    # --------------------------------------------------------
    # Timing
    # --------------------------------------------------------

    lines.append("")
    lines.append("Timing")
    lines.append("-" * 90)

    timing = data["timing"]

    if timing.get("available"):
        lines.append(
            f"Mean:   {timing['mean_seconds']:.4f} seconds"
        )
        lines.append(
            f"Median: {timing['median_seconds']:.4f} seconds"
        )
        lines.append(
            f"Min:    {timing['min_seconds']:.4f} seconds"
        )
        lines.append(
            f"Max:    {timing['max_seconds']:.4f} seconds"
        )
    else:
        lines.append("Timing information unavailable.")

    # --------------------------------------------------------
    # Label errors
    # --------------------------------------------------------

    lines.append("")
    lines.append("Likely Evaluation-Label Errors")
    lines.append("-" * 90)

    label_errors = [
        x
        for x in data["cases"]
        if x["audit_status"] == "evaluation_label_error"
    ]

    if not label_errors:
        lines.append("None detected automatically.")
    else:
        for x in label_errors:
            lines.append(
                f"Q{x['index']} | {x['domain']} | "
                f"Reference={x['reference_answer']} | "
                f"Model={x['model_answer']} | "
                f"Method={x['equivalence_method']}"
            )

    # --------------------------------------------------------
    # Manual review
    # --------------------------------------------------------

    lines.append("")
    lines.append("Manual Review Recommendations")
    lines.append("-" * 90)
    lines.append(
        "Review all automatically detected evaluation-label errors first."
    )
    lines.append(
        "Then review the lowest-confidence genuine errors in each mechanism."
    )
    lines.append(
        "The sample is deterministic, not a statistically random sample."
    )

    lines.append("")
    lines.append("=" * 90)
    lines.append("END OF AUDIT")
    lines.append("=" * 90)

    OUTPUT_TXT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    print("=" * 90)
    print("GEMMA 3 MATH-500 POST-HOC ERROR AUDIT")
    print("=" * 90)
    print()

    # --------------------------------------------------------
    # Check input
    # --------------------------------------------------------

    if not INPUT_JSON.exists():

        print("ERROR: Input results file not found.")
        print()
        print(f"Expected:")
        print(f"  {INPUT_JSON}")
        print()
        print("Check that you are using the original Gemma 3")
        print("MATH-500 evaluation results.")
        return 1

    print(f"Input:")
    print(f"  {INPUT_JSON}")
    print()

    # --------------------------------------------------------
    # Load JSON
    # --------------------------------------------------------

    try:
        with INPUT_JSON.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

    except Exception as exc:
        print(f"ERROR: Could not read JSON: {exc}")
        return 1

    # --------------------------------------------------------
    # Extract records
    # --------------------------------------------------------

    if isinstance(data, dict):

        if isinstance(data.get("results"), list):
            records = data["results"]

        elif isinstance(data.get("data"), list):
            records = data["data"]

        elif isinstance(data.get("evaluations"), list):
            records = data["evaluations"]

        else:
            print(
                "ERROR: JSON does not contain a recognized result list "
                "('results', 'data', or 'evaluations')."
            )
            return 1

    elif isinstance(data, list):
        records = data

    else:
        print("ERROR: Unexpected JSON structure.")
        return 1

    print(f"Records loaded: {len(records)}")

    if len(records) != 500:
        print(
            f"WARNING: Expected 500 records but found {len(records)}."
        )

    print()

    # --------------------------------------------------------
    # Audit
    # --------------------------------------------------------

    audited = []

    for index, record in enumerate(records):

        if not isinstance(record, dict):
            print(
                f"WARNING: Record {index + 1} is not a dictionary; "
                "marking unclear."
            )

            audited.append(
                {
                    "index": index + 1,
                    "question_id": str(index + 1),
                    "subject": "",
                    "domain": "Other",
                    "level": "",
                    "evaluator_math_correct": None,
                    "evaluator_strict_correct": None,
                    "audit_status": "unclear",
                    "answer_equivalent": False,
                    "equivalence_method": "invalid_record",
                    "reference_answer": "",
                    "model_answer": "",
                    "compared_model_answer": "",
                    "model_solution": "",
                    "error_mechanism": "",
                    "mechanism_confidence": "",
                    "mechanism_rationale": "",
                    "audit_confidence": 0.10,
                    "audit_rationale": "Record is not a valid dictionary.",
                    "extraction_method": "",
                    "elapsed_seconds": None,
                    "original_error": "",
                }
            )

            continue

        audited.append(
            audit_case(index, record)
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = make_summary(audited)

    mechanisms = mechanism_distribution(audited)

    domains = domain_distribution(audited)

    crosstab = mechanism_domain_crosstab(audited)

    timing = timing_summary(audited)

    manual_review = make_manual_review_sample(audited)

    # --------------------------------------------------------
    # Source metadata
    # --------------------------------------------------------

    source_metadata = {
        "input_file": str(INPUT_JSON),
        "input_file_name": INPUT_JSON.name,
        "total_records_loaded": len(records),
        "sympy_available": SYMPY_AVAILABLE,
        "inference_performed": False,
        "original_evaluation_modified": False,
        "audit_is_post_hoc": True,
        "answer_equivalence_is_heuristic": True,
        "mechanism_classification_is_heuristic": True,
        "manual_validation_required": True,
    }

    # --------------------------------------------------------
    # Full output
    # --------------------------------------------------------

    output = {
        "analysis_status": "complete",
        "analysis_type": "post_hoc_gemma3_math500_audit",
        "inference_performed": False,
        "original_evaluation_modified": False,
        "source_metadata": source_metadata,
        "summary": summary,
        "mechanism_distribution": mechanisms,
        "domain_distribution": domains,
        "mechanism_domain_crosstab": crosstab,
        "timing": timing,
        "manual_review_sample": manual_review,
        "cases": audited,
    }

    # --------------------------------------------------------
    # Write JSON
    # --------------------------------------------------------

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Write CSV
    # --------------------------------------------------------

    write_csv(audited)

    # --------------------------------------------------------
    # Write TXT
    # --------------------------------------------------------

    write_text_report(output)

    # --------------------------------------------------------
    # Terminal summary
    # --------------------------------------------------------

    print("=" * 90)
    print("AUDIT COMPLETE")
    print("=" * 90)
    print()

    print(f"Total questions:                  {summary['total_questions']}")
    print(
        f"Original math errors:             "
        f"{summary['evaluator_math_errors']}"
    )
    print(
        f"Equivalent answers detected:      "
        f"{summary['independently_equivalent_answers']}"
    )
    print(
        f"Evaluation label errors:          "
        f"{summary['evaluation_label_errors']}"
    )
    print(
        f"Genuine mathematical errors:      "
        f"{summary['genuine_math_errors']}"
    )
    print(
        f"Unclear cases:                    "
        f"{summary['unclear_cases']}"
    )
    print()

    print(
        f"Original mathematical accuracy:   "
        f"{summary['evaluator_mathematical_accuracy_percent']:.2f}%"
    )

    print(
        f"Original strict accuracy:         "
        f"{summary['evaluator_strict_accuracy_percent']:.2f}%"
    )

    print(
        f"Audit-corrected accuracy:         "
        f"{summary['audit_corrected_accuracy_percent']:.2f}%"
    )

    print()

    print("Genuine error mechanisms:")
    for mechanism, stats in mechanisms.items():

        if stats["count"] > 0:
            print(
                f"  {mechanism:<32} "
                f"{stats['count']:>3} "
                f"({stats['percent_of_genuine_errors']:.2f}%)"
            )

    print()

    print("Output files:")
    print(f"  {OUTPUT_JSON}")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_TXT}")
    print()

    print("IMPORTANT:")
    print(
        "Automatically detected label errors and error mechanisms "
        "should be manually validated before being reported as "
        "research ground truth."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())

