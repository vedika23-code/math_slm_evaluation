#!/usr/bin/env python3
"""
MATH-500 Gemma 3 Error Analysis
================================

Post-hoc analysis of an existing Gemma 3 MATH-500 evaluation.

IMPORTANT:
    - Does NOT call Ollama.
    - Does NOT rerun Gemma 3.
    - Does NOT modify the original evaluation JSON.
    - Reads the existing 500 evaluation records.
    - Identifies mathematical failures.
    - Separately identifies mathematically-correct but
      strict-evaluation-failed cases.
    - Assigns transparent heuristic error categories.
    - Produces JSON, CSV, and TXT reports.

Input:
    results/math500_gemma3_full_500_steps.json

Outputs:
    results/gemma3_error_analysis.json
    results/gemma3_error_analysis.csv
    results/gemma3_error_analysis.txt

Expected categories:
    1. arithmetic_calculation
    2. algebraic_manipulation
    3. conceptual_misunderstanding
    4. logical_reasoning
    5. incorrect_formula_theorem
    6. incomplete_reasoning
    7. interpretation_misreading
    8. geometry_specific
    9. counting_probability
    10. number_theory
    11. precalculus_functions_trigonometry
    12. extraction_or_formatting
    13. other_unclear

IMPORTANT RESEARCH NOTE:
    These classifications are heuristic automatic labels.
    They should not be presented as human-validated ground truth
    without manual validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_INPUT = Path(
    "results/math500_gemma3_full_500_steps.json"
)

DEFAULT_JSON_OUTPUT = Path(
    "results/gemma3_error_analysis.json"
)

DEFAULT_CSV_OUTPUT = Path(
    "results/gemma3_error_analysis.csv"
)

DEFAULT_TXT_OUTPUT = Path(
    "results/gemma3_error_analysis.txt"
)

EXPECTED_TOTAL = 500


ERROR_CATEGORIES = [
    "arithmetic_calculation",
    "algebraic_manipulation",
    "conceptual_misunderstanding",
    "logical_reasoning",
    "incorrect_formula_theorem",
    "incomplete_reasoning",
    "interpretation_misreading",
    "geometry_specific",
    "counting_probability",
    "number_theory",
    "precalculus_functions_trigonometry",
    "extraction_or_formatting",
    "other_unclear",
]


CATEGORY_LABELS = {
    "arithmetic_calculation":
        "Arithmetic/calculation error",

    "algebraic_manipulation":
        "Algebraic manipulation error",

    "conceptual_misunderstanding":
        "Conceptual misunderstanding",

    "logical_reasoning":
        "Logical/reasoning error",

    "incorrect_formula_theorem":
        "Incorrect formula/theorem",

    "incomplete_reasoning":
        "Incomplete reasoning",

    "interpretation_misreading":
        "Interpretation/misreading",

    "geometry_specific":
        "Geometry-specific error",

    "counting_probability":
        "Counting/probability error",

    "number_theory":
        "Number-theory error",

    "precalculus_functions_trigonometry":
        "Precalculus/function/trigonometry error",

    "extraction_or_formatting":
        "Extraction/formatting issue",

    "other_unclear":
        "Other/unclear",
}


# ============================================================================
# GENERAL UTILITIES
# ============================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def safe_bool(value: Any) -> bool:
    """Safely convert common JSON boolean representations."""

    if isinstance(value, bool):
        return value

    if value is None:
        return False

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {
            "true",
            "1",
            "yes",
            "y",
        }:
            return True

        if normalized in {
            "false",
            "0",
            "no",
            "n",
            "",
            "none",
            "null",
        }:
            return False

    return bool(value)


def safe_text(value: Any) -> str:
    """Convert a value to text without raising errors."""

    if value is None:
        return ""

    return str(value)


def normalize_text(text: str) -> str:
    """Normalize text for heuristic analysis."""

    text = safe_text(text).lower()

    replacements = {
        "π": " pi ",
        "√": " sqrt ",
        "×": " x ",
        "÷": " / ",
        "−": " - ",
        "–": " - ",
        "—": " - ",
        "\n": " ",
        "\t": " ",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def contains_any(text: str, terms: list[str]) -> bool:
    return any(term in text for term in terms)


def count_occurrences(text: str, terms: list[str]) -> int:
    return sum(text.count(term) for term in terms)


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)

        if not math.isfinite(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


# ============================================================================
# DATA LOADING
# ============================================================================

def load_results(
    path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Load the existing evaluation JSON.

    Supported structures:

        {
            "metadata": {...},
            "results": [...]
        }

    or:

        {
            "metadata": {...},
            "evaluation_results": [...]
        }

    or simply:

        [...]
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Input file does not exist:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        payload = json.load(file)

    if isinstance(payload, dict):

        metadata = payload.get(
            "metadata",
            {},
        )

        results = payload.get(
            "results"
        )

        if results is None:
            results = payload.get(
                "evaluation_results"
            )

        if results is None:
            raise ValueError(
                "JSON object was found, but neither "
                "'results' nor 'evaluation_results' exists."
            )

    elif isinstance(payload, list):

        metadata = {}
        results = payload

    else:

        raise ValueError(
            "Unsupported JSON structure. "
            "Expected a dictionary or list."
        )

    if not isinstance(results, list):
        raise ValueError(
            "The evaluation results are not stored as a list."
        )

    normalized_results: list[dict[str, Any]] = []

    for index, item in enumerate(results, start=1):

        if not isinstance(item, dict):
            raise ValueError(
                f"Result #{index} is not a JSON object."
            )

        normalized_results.append(item)

    return metadata, normalized_results


# ============================================================================
# FIELD EXTRACTION
# ============================================================================

def get_question_number(
    result: dict[str, Any],
    fallback: int,
) -> Any:

    for key in (
        "question_number",
        "question_index",
        "index",
        "benchmark_index",
    ):

        if key in result:
            return result[key]

    return fallback


def get_subject(
    result: dict[str, Any],
) -> str:

    value = result.get("subject")

    if value is None:
        return "UNKNOWN"

    text = str(value).strip()

    if not text:
        return "UNKNOWN"

    return text


def get_level(
    result: dict[str, Any],
) -> str:

    value = result.get("level")

    if value is None:
        return "UNKNOWN"

    text = str(value).strip()

    if not text:
        return "UNKNOWN"

    return text


def get_problem(
    result: dict[str, Any],
) -> str:

    for key in (
        "problem",
        "question",
        "prompt",
    ):

        if key in result:
            return safe_text(
                result[key]
            )

    return ""


def get_reference_answer(
    result: dict[str, Any],
) -> str:

    for key in (
        "reference_answer",
        "reference",
        "gold_answer",
        "answer",
    ):

        if key in result:
            return safe_text(
                result[key]
            )

    return ""


def get_model_answer(
    result: dict[str, Any],
) -> str:

    for key in (
        "model_answer",
        "extracted_answer",
        "answer_extracted",
    ):

        if key in result:
            return safe_text(
                result[key]
            )

    return ""


def get_model_solution(
    result: dict[str, Any],
) -> str:

    for key in (
        "model_solution",
        "solution",
        "reasoning",
        "response",
    ):

        if key in result:
            return safe_text(
                result[key]
            )

    return ""


# ============================================================================
# HEURISTIC VOCABULARY
# ============================================================================

ARITHMETIC_TERMS = [
    "calculate",
    "calculation",
    "computed",
    "compute",
    "multiply",
    "multiplication",
    "divide",
    "division",
    "addition",
    "subtraction",
    "sum",
    "product",
    "difference",
    "quotient",
    "arithmetic",
    "carry",
    "borrow",
]

ALGEBRA_TERMS = [
    "equation",
    "equations",
    "solve for",
    "solve",
    "variable",
    "variables",
    "factor",
    "factoring",
    "expand",
    "expanding",
    "polynomial",
    "quadratic",
    "linear",
    "coefficient",
    "substitution",
    "substitute",
    "eliminate",
    "simultaneous",
    "expression",
    "inequality",
    "inequalities",
    "system of equations",
]

CONCEPT_TERMS = [
    "definition",
    "means that",
    "by definition",
    "property",
    "principle",
    "concept",
    "meaning",
    "criterion",
    "condition",
]

LOGIC_TERMS = [
    "therefore",
    "hence",
    "implies",
    "if and only if",
    "iff",
    "contradiction",
    "assume",
    "suppose",
    "logical",
    "necessarily",
    "sufficient",
    "necessary",
    "case",
    "cases",
]

FORMULA_TERMS = [
    "formula",
    "theorem",
    "pythagorean",
    "quadratic formula",
    "law of sines",
    "law of cosines",
    "distance formula",
    "midpoint formula",
    "area formula",
    "volume formula",
    "binomial theorem",
]

GEOMETRY_TERMS = [
    "triangle",
    "triangles",
    "circle",
    "circles",
    "circumference",
    "radius",
    "diameter",
    "angle",
    "angles",
    "polygon",
    "quadrilateral",
    "rectangle",
    "square",
    "parallelogram",
    "trapezoid",
    "sphere",
    "cylinder",
    "cone",
    "prism",
    "perimeter",
    "area",
    "volume",
    "parallel",
    "perpendicular",
    "coordinate plane",
    "arc",
    "chord",
    "tangent",
]

PROBABILITY_TERMS = [
    "probability",
    "probabilities",
    "random",
    "chance",
    "odds",
    "sample space",
    "expected value",
    "expected",
    "event",
    "conditional probability",
    "independent",
    "dependent",
    "combination",
    "permutation",
    "choose",
    "binomial",
    "counting",
]

NUMBER_THEORY_TERMS = [
    "prime",
    "primes",
    "divisible",
    "divisibility",
    "factor",
    "factors",
    "multiple",
    "multiples",
    "gcd",
    "lcm",
    "greatest common divisor",
    "least common multiple",
    "modulo",
    "modular",
    "remainder",
    "integer",
    "integers",
    "congruent",
    "coprime",
    "odd",
    "even",
    "number theory",
]

PRECALCULUS_TERMS = [
    "function",
    "functions",
    "f(x)",
    "domain",
    "range",
    "inverse",
    "logarithm",
    "log",
    "exponential",
    "sine",
    "cosine",
    "tangent",
    "trigonometric",
    "trigonometry",
    "radian",
    "radians",
    "degree",
    "degrees",
    "sequence",
    "series",
    "parabola",
    "vertex",
    "asymptote",
]

INTERPRETATION_TERMS = [
    "how many",
    "how much",
    "remaining",
    "left over",
    "at least",
    "at most",
    "exactly",
    "minimum",
    "maximum",
    "total",
    "per day",
    "per hour",
    "per week",
    "word problem",
    "scenario",
]

INCOMPLETE_TERMS = [
    "cannot solve",
    "can't solve",
    "unable to solve",
    "cannot determine",
    "not enough information",
    "insufficient information",
    "i am not sure",
    "i'm not sure",
    "unclear how",
    "i don't know",
    "i do not know",
]


# ============================================================================
# SIGNAL ANALYSIS
# ============================================================================

def subject_signals(
    subject: str,
    problem: str,
) -> dict[str, int]:

    text = normalize_text(
        subject + " " + problem
    )

    return {
        "geometry": count_occurrences(
            text,
            GEOMETRY_TERMS,
        ),

        "probability": count_occurrences(
            text,
            PROBABILITY_TERMS,
        ),

        "number_theory": count_occurrences(
            text,
            NUMBER_THEORY_TERMS,
        ),

        "precalculus": count_occurrences(
            text,
            PRECALCULUS_TERMS,
        ),

        "algebra": count_occurrences(
            text,
            ALGEBRA_TERMS,
        ),

        "arithmetic": count_occurrences(
            text,
            ARITHMETIC_TERMS,
        ),

        "concept": count_occurrences(
            text,
            CONCEPT_TERMS,
        ),

        "logic": count_occurrences(
            text,
            LOGIC_TERMS,
        ),

        "formula": count_occurrences(
            text,
            FORMULA_TERMS,
        ),

        "interpretation": count_occurrences(
            text,
            INTERPRETATION_TERMS,
        ),
    }


# ============================================================================
# EXTRACTION DETECTION
# ============================================================================

def detect_extraction_problem(
    result: dict[str, Any],
    model_answer: str,
    model_solution: str,
) -> tuple[bool, str]:

    extraction_method = normalize_text(
        safe_text(
            result.get("extraction_method")
        )
    )

    error = normalize_text(
        safe_text(
            result.get("error")
        )
    )

    if any(
        term in extraction_method
        for term in (
            "corrupted",
            "failed",
            "error",
            "missing",
        )
    ):

        return (
            True,
            "The extraction method indicates a response/extraction problem.",
        )

    if error:

        return (
            True,
            f"Evaluation record contains an error: {error}",
        )

    if (
        not model_answer.strip()
        and model_solution.strip()
    ):

        return (
            True,
            "A model solution exists, but no extracted final answer was recorded.",
        )

    return False, ""


# ============================================================================
# INCOMPLETE REASONING DETECTION
# ============================================================================

def detect_incomplete_reasoning(
    solution: str,
) -> tuple[bool, str]:

    text = normalize_text(solution)

    if not text:

        return (
            True,
            "The model solution is empty.",
        )

    if len(text) < 20:

        return (
            True,
            "The model solution is extremely short.",
        )

    for pattern in INCOMPLETE_TERMS:

        if pattern in text:

            return (
                True,
                (
                    "The model response contains an explicit "
                    f"incompleteness signal: '{pattern}'."
                ),
            )

    return False, ""


# ============================================================================
# FORMULA / THEOREM DETECTION
# ============================================================================

def detect_formula_issue(
    problem: str,
    solution: str,
) -> tuple[bool, str]:

    problem_text = normalize_text(problem)
    solution_text = normalize_text(solution)

    formula_terms = [
        "pythagorean theorem",
        "pythagorean",
        "quadratic formula",
        "law of sines",
        "law of cosines",
        "distance formula",
        "midpoint formula",
        "area formula",
        "volume formula",
        "binomial theorem",
    ]

    matched_problem = [
        term
        for term in formula_terms
        if term in problem_text
    ]

    matched_solution = [
        term
        for term in formula_terms
        if term in solution_text
    ]

    # Important:
    # Merely mentioning a formula does NOT prove misuse.
    # Therefore this function only returns a weak signal when
    # the solution contains language suggesting an incorrect
    # application.

    misuse_terms = [
        "wrong formula",
        "incorrect formula",
        "use the wrong formula",
        "formula is",
        "therefore",
        "so we use",
    ]

    if matched_solution and contains_any(
        solution_text,
        misuse_terms,
    ):

        return (
            True,
            (
                "The solution explicitly invokes a formula/theorem "
                "and contains possible formula-application language: "
                + ", ".join(matched_solution)
            ),
        )

    # If the problem explicitly demands a theorem and the model
    # solution never shows an appropriate application, mark only
    # as a weak signal. This remains low confidence.
    if matched_problem and not matched_solution:

        return (
            True,
            (
                "The problem references a formula/theorem, but the "
                "model solution does not explicitly invoke it."
            ),
        )

    return False, ""


# ============================================================================
# INTERPRETATION DETECTION
# ============================================================================

def detect_interpretation_issue(
    problem: str,
    solution: str,
) -> tuple[bool, str]:

    problem_text = normalize_text(problem)
    solution_text = normalize_text(solution)

    strong_terms = [
        "at least",
        "at most",
        "exactly",
        "remaining",
        "left over",
        "minimum",
        "maximum",
        "total number",
    ]

    matched = [
        term
        for term in strong_terms
        if term in problem_text
    ]

    if not matched:
        return False, ""

    # Look for explicit contradiction between requested quantity
    # and the quantity the model claims to compute.
    mismatch_patterns = [
        "instead",
        "rather than",
        "not what",
        "but the question asks",
        "question asks for",
        "we need the other",
        "i interpreted",
    ]

    if contains_any(
        solution_text,
        mismatch_patterns,
    ):

        return (
            True,
            (
                "The problem contains interpretation-sensitive "
                f"language ({', '.join(matched)}) and the solution "
                "contains an explicit interpretation/mismatch signal."
            ),
        )

    return False, ""


# ============================================================================
# ERROR CLASSIFICATION
# ============================================================================

def classify_error(
    result: dict[str, Any],
) -> tuple[str, float, str]:

    problem = get_problem(result)
    solution = get_model_solution(result)
    model_answer = get_model_answer(result)
    subject = get_subject(result)

    problem_text = normalize_text(problem)
    solution_text = normalize_text(solution)

    combined = (
        problem_text
        + " "
        + solution_text
    )

    signals = subject_signals(
        subject,
        problem,
    )

    # ------------------------------------------------------------------------
    # 1. Extraction / formatting
    # ------------------------------------------------------------------------

    extraction_problem, extraction_reason = (
        detect_extraction_problem(
            result=result,
            model_answer=model_answer,
            model_solution=solution,
        )
    )

    if extraction_problem:

        return (
            "extraction_or_formatting",
            0.92,
            extraction_reason,
        )

    # ------------------------------------------------------------------------
    # 2. Incomplete reasoning
    # ------------------------------------------------------------------------

    incomplete, incomplete_reason = (
        detect_incomplete_reasoning(
            solution
        )
    )

    if incomplete:

        return (
            "incomplete_reasoning",
            0.88,
            incomplete_reason,
        )

    # ------------------------------------------------------------------------
    # 3. Explicit interpretation/misreading
    # ------------------------------------------------------------------------

    interpretation_issue, interpretation_reason = (
        detect_interpretation_issue(
            problem,
            solution,
        )
    )

    if interpretation_issue:

        return (
            "interpretation_misreading",
            0.78,
            interpretation_reason,
        )

    # ------------------------------------------------------------------------
    # 4. Geometry
    # ------------------------------------------------------------------------

    if signals["geometry"] >= 2:

        geometry_terms_in_solution = [
            "angle",
            "triangle",
            "circle",
            "radius",
            "diameter",
            "area",
            "perimeter",
            "volume",
            "similar",
            "congruent",
            "parallel",
            "perpendicular",
        ]

        solution_geometry_count = count_occurrences(
            solution_text,
            geometry_terms_in_solution,
        )

        if solution_geometry_count >= 2:

            return (
                "geometry_specific",
                0.76,
                (
                    "The problem and model solution contain "
                    "multiple geometry-specific terms."
                ),
            )

    # ------------------------------------------------------------------------
    # 5. Probability / counting
    # ------------------------------------------------------------------------

    if signals["probability"] >= 2:

        probability_terms = [
            "probability",
            "sample space",
            "conditional probability",
            "permutation",
            "combination",
            "expected value",
            "binomial",
            "counting",
        ]

        if contains_any(
            combined,
            probability_terms,
        ):

            return (
                "counting_probability",
                0.78,
                (
                    "The problem contains strong probability/"
                    "counting signals."
                ),
            )

    # ------------------------------------------------------------------------
    # 6. Number theory
    # ------------------------------------------------------------------------

    if signals["number_theory"] >= 2:

        number_theory_terms = [
            "prime",
            "divisible",
            "modulo",
            "modular",
            "remainder",
            "gcd",
            "lcm",
            "coprime",
            "congruent",
        ]

        if contains_any(
            combined,
            number_theory_terms,
        ):

            return (
                "number_theory",
                0.78,
                (
                    "The problem contains strong number-theory "
                    "signals."
                ),
            )

    # ------------------------------------------------------------------------
    # 7. Precalculus / functions / trigonometry
    # ------------------------------------------------------------------------

    if signals["precalculus"] >= 2:

        precalculus_terms = [
            "function",
            "logarithm",
            "exponential",
            "trigonometric",
            "sine",
            "cosine",
            "tangent",
            "radian",
            "sequence",
            "series",
            "asymptote",
        ]

        if contains_any(
            combined,
            precalculus_terms,
        ):

            return (
                "precalculus_functions_trigonometry",
                0.76,
                (
                    "The problem contains strong function/"
                    "precalculus/trigonometry signals."
                ),
            )

    # ------------------------------------------------------------------------
    # 8. Formula / theorem
    # ------------------------------------------------------------------------

    formula_issue, formula_reason = (
        detect_formula_issue(
            problem,
            solution,
        )
    )

    if formula_issue:

        return (
            "incorrect_formula_theorem",
            0.58,
            formula_reason,
        )

    # ------------------------------------------------------------------------
    # 9. Algebraic manipulation
    # ------------------------------------------------------------------------

    algebra_score = signals["algebra"]

    algebra_operations = [
        "expand",
        "expanded",
        "factor",
        "factored",
        "substitute",
        "substitution",
        "solve",
        "simplify",
        "simplified",
        "equation",
        "inequality",
        "coefficient",
        "quadratic",
        "polynomial",
    ]

    algebra_operation_count = count_occurrences(
        solution_text,
        algebra_operations,
    )

    if (
        algebra_score >= 2
        and algebra_operation_count >= 2
    ):

        return (
            "algebraic_manipulation",
            0.76,
            (
                "The problem and solution contain repeated "
                "algebraic manipulation operations."
            ),
        )

    # ------------------------------------------------------------------------
    # 10. Arithmetic / calculation
    # ------------------------------------------------------------------------

    arithmetic_score = signals["arithmetic"]

    arithmetic_solution_terms = [
        "calculate",
        "calculated",
        "computed",
        "compute",
        "multiply",
        "divide",
        "sum",
        "difference",
        "product",
        "quotient",
    ]

    arithmetic_solution_count = count_occurrences(
        solution_text,
        arithmetic_solution_terms,
    )

    if (
        arithmetic_score >= 2
        and arithmetic_solution_count >= 1
    ):

        return (
            "arithmetic_calculation",
            0.70,
            (
                "The problem and model solution contain "
                "substantial arithmetic/calculation signals."
            ),
        )

    # ------------------------------------------------------------------------
    # 11. Logical reasoning
    # ------------------------------------------------------------------------

    logic_solution_terms = [
        "therefore",
        "hence",
        "implies",
        "contradiction",
        "assume",
        "suppose",
        "case",
        "cases",
        "if and only if",
    ]

    logic_solution_count = count_occurrences(
        solution_text,
        logic_solution_terms,
    )

    if (
        signals["logic"] >= 1
        and logic_solution_count >= 2
    ):

        return (
            "logical_reasoning",
            0.66,
            (
                "The solution contains multiple logical or "
                "case-based reasoning signals."
            ),
        )

    # ------------------------------------------------------------------------
    # 12. Conceptual misunderstanding
    # ------------------------------------------------------------------------

    concept_solution_terms = [
        "by definition",
        "definition",
        "property",
        "principle",
        "criterion",
        "means that",
    ]

    concept_solution_count = count_occurrences(
        solution_text,
        concept_solution_terms,
    )

    if (
        signals["concept"] >= 1
        and concept_solution_count >= 1
    ):

        return (
            "conceptual_misunderstanding",
            0.60,
            (
                "The response relies on a mathematical definition "
                "or property."
            ),
        )

    # ------------------------------------------------------------------------
    # 13. Subject metadata fallback
    # ------------------------------------------------------------------------

    subject_lower = normalize_text(
        subject
    )

    if "geometry" in subject_lower:

        return (
            "geometry_specific",
            0.52,
            "Subject metadata indicates Geometry.",
        )

    if (
        "probability" in subject_lower
        or "counting" in subject_lower
    ):

        return (
            "counting_probability",
            0.52,
            "Subject metadata indicates Counting/Probability.",
        )

    if "number theory" in subject_lower:

        return (
            "number_theory",
            0.52,
            "Subject metadata indicates Number Theory.",
        )

    if (
        "precalculus" in subject_lower
        or "trigonometry" in subject_lower
    ):

        return (
            "precalculus_functions_trigonometry",
            0.52,
            "Subject metadata indicates Precalculus/Trigonometry.",
        )

    if "algebra" in subject_lower:

        return (
            "algebraic_manipulation",
            0.52,
            "Subject metadata indicates Algebra.",
        )

    # ------------------------------------------------------------------------
    # 14. Final fallback
    # ------------------------------------------------------------------------

    return (
        "other_unclear",
        0.30,
        (
            "No sufficiently strong deterministic signal was "
            "identified. Manual inspection is recommended."
        ),
    )


# ============================================================================
# STRICT VS MATHEMATICAL CORRECTNESS
# ============================================================================

def identify_strict_only_failures(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    """
    Return cases where:
        mathematical_correct == True
        strict_correct == False
    """

    output: list[dict[str, Any]] = []

    for position, result in enumerate(
        results,
        start=1,
    ):

        math_correct = safe_bool(
            result.get(
                "mathematical_correct"
            )
        )

        strict_correct = safe_bool(
            result.get(
                "strict_correct"
            )
        )

        if (
            math_correct
            and not strict_correct
        ):

            output.append({
                "position": position,
                "question_number": get_question_number(
                    result,
                    position,
                ),
                "benchmark_index": result.get(
                    "benchmark_index"
                ),
                "subject": get_subject(result),
                "level": get_level(result),
                "problem": get_problem(result),
                "reference_answer": get_reference_answer(
                    result
                ),
                "model_answer": get_model_answer(result),
                "model_solution": get_model_solution(result),
                "extraction_method": safe_text(
                    result.get("extraction_method")
                ),
                "elapsed_seconds": result.get(
                    "elapsed_seconds"
                ),
                "error": safe_text(
                    result.get("error")
                ),
            })

    return output


# ============================================================================
# ERROR ANALYSIS
# ============================================================================

def analyze_errors(
    results: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
]:

    errors: list[dict[str, Any]] = []
    strict_only: list[dict[str, Any]] = []

    for position, result in enumerate(
        results,
        start=1,
    ):

        math_correct = safe_bool(
            result.get(
                "mathematical_correct"
            )
        )

        strict_correct = safe_bool(
            result.get(
                "strict_correct"
            )
        )

        # --------------------------------------------------------
        # Mathematically correct but strict incorrect
        # --------------------------------------------------------

        if (
            math_correct
            and not strict_correct
        ):

            strict_only.append({
                "position": position,
                "question_number": get_question_number(
                    result,
                    position,
                ),
                "benchmark_index": result.get(
                    "benchmark_index"
                ),
                "subject": get_subject(result),
                "level": get_level(result),
                "problem": get_problem(result),
                "reference_answer": get_reference_answer(
                    result
                ),
                "model_answer": get_model_answer(result),
                "model_solution": get_model_solution(result),
                "extraction_method": safe_text(
                    result.get("extraction_method")
                ),
                "elapsed_seconds": result.get(
                    "elapsed_seconds"
                ),
                "error": safe_text(
                    result.get("error")
                ),
            })

        # --------------------------------------------------------
        # Mathematical errors
        # --------------------------------------------------------

        if not math_correct:

            category, confidence, rationale = (
                classify_error(result)
            )

            errors.append({
                "position": position,

                "question_number": get_question_number(
                    result,
                    position,
                ),

                "benchmark_index": result.get(
                    "benchmark_index"
                ),

                "subject": get_subject(result),

                "level": get_level(result),

                "error_category": category,

                "error_category_label":
                    CATEGORY_LABELS[category],

                "classification_confidence":
                    confidence,

                "classification_rationale":
                    rationale,

                "problem": get_problem(result),

                "reference_answer":
                    get_reference_answer(result),

                "model_answer":
                    get_model_answer(result),

                "model_solution":
                    get_model_solution(result),

                "extraction_method":
                    safe_text(
                        result.get(
                            "extraction_method"
                        )
                    ),

                "elapsed_seconds":
                    result.get(
                        "elapsed_seconds"
                    ),

                "error":
                    safe_text(
                        result.get(
                            "error"
                        )
                    ),
            })

    return errors, strict_only


# ============================================================================
# STATISTICS
# ============================================================================

def percentage(
    numerator: int,
    denominator: int,
) -> float:

    if denominator == 0:
        return 0.0

    return (
        100.0
        * numerator
        / denominator
    )


def grouped_accuracy(
    results: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, Any]]:

    groups: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for result in results:

        value = result.get(field)

        if (
            value is None
            or str(value).strip() == ""
        ):

            value = "UNKNOWN"

        groups[
            str(value)
        ].append(result)

    output: dict[
        str,
        dict[str, Any],
    ] = {}

    for group_name in sorted(groups):

        items = groups[group_name]

        total = len(items)

        math_correct = sum(
            safe_bool(
                item.get(
                    "mathematical_correct"
                )
            )
            for item in items
        )

        strict_correct = sum(
            safe_bool(
                item.get(
                    "strict_correct"
                )
            )
            for item in items
        )

        output[group_name] = {
            "total": total,

            "mathematical_correct":
                math_correct,

            "mathematical_incorrect":
                total - math_correct,

            "mathematical_accuracy_percent":
                percentage(
                    math_correct,
                    total,
                ),

            "strict_correct":
                strict_correct,

            "strict_incorrect":
                total - strict_correct,

            "strict_accuracy_percent":
                percentage(
                    strict_correct,
                    total,
                ),
        }

    return output


def category_statistics(
    errors: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:

    groups: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for error in errors:

        groups[
            error["error_category"]
        ].append(error)

    total_errors = len(errors)

    output: dict[
        str,
        dict[str, Any],
    ] = {}

    for category in ERROR_CATEGORIES:

        items = groups.get(
            category,
            [],
        )

        count = len(items)

        confidences = [
            float(
                item[
                    "classification_confidence"
                ]
            )
            for item in items
        ]

        output[category] = {
            "label":
                CATEGORY_LABELS[category],

            "count":
                count,

            "percentage_of_errors":
                percentage(
                    count,
                    total_errors,
                ),

            "average_classification_confidence":
                (
                    statistics.mean(
                        confidences
                    )
                    if confidences
                    else 0.0
                ),

            "high_confidence_count":
                sum(
                    c >= 0.75
                    for c in confidences
                ),

            "low_confidence_count":
                sum(
                    c < 0.60
                    for c in confidences
                ),

            "manual_review_recommended":
                (
                    category == "other_unclear"
                    or any(
                        c < 0.60
                        for c in confidences
                    )
                ),
        }

    return output


def category_by_subject(
    errors: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:

    output: dict[
        str,
        dict[str, int],
    ] = defaultdict(
        lambda: defaultdict(int)
    )

    for error in errors:

        subject = error["subject"]
        category = error["error_category"]

        output[subject][category] += 1

    return {
        subject: dict(
            sorted(
                categories.items()
            )
        )
        for subject, categories in sorted(
            output.items()
        )
    }


def category_by_level(
    errors: list[dict[str, Any]],
) -> dict[str, dict[str, int]]:

    output: dict[
        str,
        dict[str, int],
    ] = defaultdict(
        lambda: defaultdict(int)
    )

    for error in errors:

        level = error["level"]
        category = error["error_category"]

        output[level][category] += 1

    return {
        level: dict(
            sorted(
                categories.items()
            )
        )
        for level, categories in sorted(
            output.items()
        )
    }


# ============================================================================
# TIMING ANALYSIS
# ============================================================================

def timing_summary(
    results: list[dict[str, Any]],
) -> dict[str, Any]:

    all_times: list[float] = []
    correct_times: list[float] = []
    incorrect_times: list[float] = []

    for result in results:

        seconds = safe_float(
            result.get(
                "elapsed_seconds"
            )
        )

        if seconds is None:
            continue

        all_times.append(seconds)

        if safe_bool(
            result.get(
                "mathematical_correct"
            )
        ):

            correct_times.append(
                seconds
            )

        else:

            incorrect_times.append(
                seconds
            )

    def stats(
        values: list[float],
    ) -> dict[str, float]:

        if not values:

            return {
                "count": 0,
                "mean_seconds": 0.0,
                "median_seconds": 0.0,
                "min_seconds": 0.0,
                "max_seconds": 0.0,
            }

        return {
            "count": len(values),
            "mean_seconds":
                statistics.mean(values),
            "median_seconds":
                statistics.median(values),
            "min_seconds":
                min(values),
            "max_seconds":
                max(values),
        }

    return {
        "all":
            stats(all_times),

        "mathematically_correct":
            stats(correct_times),

        "mathematically_incorrect":
            stats(incorrect_times),
    }


# ============================================================================
# MANUAL REVIEW SAMPLE
# ============================================================================

def build_manual_review_sample(
    errors: list[dict[str, Any]],
    per_category: int = 5,
) -> list[dict[str, Any]]:

    """
    Select a deterministic low-confidence sample from each category.

    This is NOT a statistical random sample.

    Priority:
        1. Lowest confidence.
        2. Earliest record position.
    """

    groups: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for error in errors:

        groups[
            error["error_category"]
        ].append(error)

    sample: list[dict[str, Any]] = []

    for category in ERROR_CATEGORIES:

        items = groups.get(
            category,
            [],
        )

        if not items:
            continue

        ordered = sorted(
            items,
            key=lambda item: (
                item[
                    "classification_confidence"
                ],
                item["position"],
            ),
        )

        selected = ordered[
            :max(
                1,
                per_category,
            )
        ]

        for item in selected:

            sample.append({
                "error_category":
                    item["error_category"],

                "error_category_label":
                    item["error_category_label"],

                "classification_confidence":
                    item["classification_confidence"],

                "position":
                    item["position"],

                "question_number":
                    item["question_number"],

                "subject":
                    item["subject"],

                "level":
                    item["level"],

                "problem":
                    item["problem"],

                "reference_answer":
                    item["reference_answer"],

                "model_answer":
                    item["model_answer"],

                "model_solution":
                    item["model_solution"],

                "classification_rationale":
                    item["classification_rationale"],
            })

    return sample


# ============================================================================
# CSV OUTPUT
# ============================================================================

def write_csv(
    path: Path,
    errors: list[dict[str, Any]],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "position",
        "question_number",
        "benchmark_index",
        "subject",
        "level",
        "error_category",
        "error_category_label",
        "classification_confidence",
        "classification_rationale",
        "problem",
        "reference_answer",
        "model_answer",
        "model_solution",
        "extraction_method",
        "elapsed_seconds",
        "error",
    ]

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()

        for error in errors:

            writer.writerow({
                field: error.get(
                    field,
                    "",
                )
                for field in fields
            })


# ============================================================================
# TEXT REPORT
# ============================================================================

def write_text_report(
    path: Path,
    metadata: dict[str, Any],
    results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    strict_only: list[dict[str, Any]],
    category_stats: dict[str, dict[str, Any]],
    subject_stats: dict[str, dict[str, Any]],
    level_stats: dict[str, dict[str, Any]],
    timing: dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(results)

    math_correct = sum(
        safe_bool(
            result.get(
                "mathematical_correct"
            )
        )
        for result in results
    )

    strict_correct = sum(
        safe_bool(
            result.get(
                "strict_correct"
            )
        )
        for result in results
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "=" * 100
            + "\n"
        )

        file.write(
            "GEMMA 3 MATH-500 ERROR ANALYSIS\n"
        )

        file.write(
            "=" * 100
            + "\n\n"
        )

        file.write(
            "Post-hoc analysis of existing Gemma 3 MATH-500 results.\n"
        )

        file.write(
            "No model inference was performed during this analysis.\n"
        )

        file.write(
            "The original evaluation JSON was not modified.\n\n"
        )

        # --------------------------------------------------------------------
        # Overall
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "1. OVERALL RESULTS\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        file.write(
            f"Total questions:          {total}\n"
        )

        file.write(
            f"Mathematically correct:   "
            f"{math_correct}/{total} "
            f"({percentage(math_correct, total):.2f}%)\n"
        )

        file.write(
            f"Mathematically incorrect: "
            f"{len(errors)}/{total} "
            f"({percentage(len(errors), total):.2f}%)\n"
        )

        file.write(
            f"Strictly correct:         "
            f"{strict_correct}/{total} "
            f"({percentage(strict_correct, total):.2f}%)\n"
        )

        file.write(
            f"Math-correct/strict-fail: "
            f"{len(strict_only)}/{total} "
            f"({percentage(len(strict_only), total):.2f}%)\n\n"
        )

        # --------------------------------------------------------------------
        # Error categories
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "2. ERROR CATEGORY DISTRIBUTION\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        ranked_categories = sorted(
            category_stats.items(),
            key=lambda pair: (
                -pair[1]["count"],
                pair[0],
            ),
        )

        for category, stats in ranked_categories:

            if stats["count"] == 0:
                continue

            file.write(
                f"{stats['label']:<45} "
                f"{stats['count']:>4} "
                f"({stats['percentage_of_errors']:>6.2f}%) "
                f"avg_conf="
                f"{stats['average_classification_confidence']:.2f}\n"
            )

        file.write("\n")

        # --------------------------------------------------------------------
        # Subject
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "3. RESULTS BY SUBJECT\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        for subject, stats in subject_stats.items():

            file.write(
                f"{subject}\n"
            )

            file.write(
                f"  Total:       "
                f"{stats['total']}\n"
            )

            file.write(
                f"  Math correct: "
                f"{stats['mathematical_correct']}/"
                f"{stats['total']} "
                f"({stats['mathematical_accuracy_percent']:.2f}%)\n"
            )

            file.write(
                f"  Math errors: "
                f"{stats['mathematical_incorrect']}\n"
            )

            file.write(
                f"  Strict:      "
                f"{stats['strict_correct']}/"
                f"{stats['total']} "
                f"({stats['strict_accuracy_percent']:.2f}%)\n"
            )

            file.write("\n")

        # --------------------------------------------------------------------
        # Level
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "4. RESULTS BY LEVEL\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        for level, stats in level_stats.items():

            file.write(
                f"{level}\n"
            )

            file.write(
                f"  Total:       "
                f"{stats['total']}\n"
            )

            file.write(
                f"  Math correct: "
                f"{stats['mathematical_correct']}/"
                f"{stats['total']} "
                f"({stats['mathematical_accuracy_percent']:.2f}%)\n"
            )

            file.write(
                f"  Math errors: "
                f"{stats['mathematical_incorrect']}\n"
            )

            file.write("\n")

        # --------------------------------------------------------------------
        # Timing
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "5. RESPONSE-TIME ANALYSIS\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        for name, stats in timing.items():

            file.write(
                f"{name}\n"
            )

            file.write(
                f"  Count:   {stats['count']}\n"
            )

            file.write(
                f"  Mean:    {stats['mean_seconds']:.3f}s\n"
            )

            file.write(
                f"  Median:  {stats['median_seconds']:.3f}s\n"
            )

            file.write(
                f"  Minimum: {stats['min_seconds']:.3f}s\n"
            )

            file.write(
                f"  Maximum: {stats['max_seconds']:.3f}s\n\n"
            )

        # --------------------------------------------------------------------
        # Strict-only failures
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "6. MATHEMATICALLY CORRECT BUT STRICTLY INCORRECT\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        if not strict_only:

            file.write(
                "None found.\n\n"
            )

        else:

            for item in strict_only:

                file.write(
                    f"Question {item['question_number']}\n"
                )

                file.write(
                    f"Subject: {item['subject']}\n"
                )

                file.write(
                    f"Level: {item['level']}\n"
                )

                file.write(
                    f"Reference: "
                    f"{item['reference_answer']}\n"
                )

                file.write(
                    f"Model answer: "
                    f"{item['model_answer']}\n"
                )

                file.write(
                    f"Extraction: "
                    f"{item['extraction_method']}\n"
                )

                file.write(
                    f"Problem:\n"
                    f"{item['problem']}\n"
                )

                file.write(
                    f"Model solution:\n"
                    f"{item['model_solution']}\n"
                )

                file.write(
                    "-" * 80
                    + "\n"
                )

        # --------------------------------------------------------------------
        # Research validation
        # --------------------------------------------------------------------

        file.write(
            "-" * 100
            + "\n"
        )

        file.write(
            "7. RESEARCH VALIDATION NOTE\n"
        )

        file.write(
            "-" * 100
            + "\n\n"
        )

        file.write(
            "The error categories are assigned automatically using "
            "transparent deterministic heuristic rules.\n\n"
        )

        file.write(
            "Automatic classification should NOT be treated as "
            "human-validated ground truth.\n\n"
        )

        file.write(
            "For publication-quality claims, manually validate a "
            "sample from each major category and report the annotation "
            "procedure and agreement criteria.\n"
        )


# ============================================================================
# JSON REPORT
# ============================================================================

def build_json_report(
    metadata: dict[str, Any],
    results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    strict_only: list[dict[str, Any]],
    subject_stats: dict[str, dict[str, Any]],
    level_stats: dict[str, dict[str, Any]],
    category_stats: dict[str, dict[str, Any]],
    category_subject: dict[str, dict[str, int]],
    category_level: dict[str, dict[str, int]],
    timing: dict[str, Any],
    manual_sample: list[dict[str, Any]],
) -> dict[str, Any]:

    total = len(results)

    math_correct = sum(
        safe_bool(
            result.get(
                "mathematical_correct"
            )
        )
        for result in results
    )

    strict_correct = sum(
        safe_bool(
            result.get(
                "strict_correct"
            )
        )
        for result in results
    )

    return {
        "analysis_status": "complete",

        "analysis_type":
            "post_hoc_automatic_error_analysis",

        "inference_performed": False,

        "original_evaluation_modified": False,

        "source_metadata":
            metadata,

        "summary": {
            "total_questions":
                total,

            "mathematical_correct":
                math_correct,

            "mathematical_incorrect":
                len(errors),

            "mathematical_accuracy_percent":
                percentage(
                    math_correct,
                    total,
                ),

            "strict_correct":
                strict_correct,

            "strict_incorrect":
                total - strict_correct,

            "strict_accuracy_percent":
                percentage(
                    strict_correct,
                    total,
                ),

            "mathematically_correct_strictly_incorrect":
                len(strict_only),

            "mathematically_correct_strictly_incorrect_percent":
                percentage(
                    len(strict_only),
                    total,
                ),
        },

        "classification": {
            "method":
                "transparent_deterministic_heuristics",

            "warning":
                (
                    "Automatic categories require manual validation "
                    "before being treated as publication-grade "
                    "annotations."
                ),

            "categories":
                ERROR_CATEGORIES,

            "category_labels":
                CATEGORY_LABELS,

            "category_statistics":
                category_stats,

            "category_by_subject":
                category_subject,

            "category_by_level":
                category_level,
        },

        "subject_statistics":
            subject_stats,

        "level_statistics":
            level_stats,

        "timing":
            timing,

        "strict_only_cases":
            strict_only,

        "mathematical_errors":
            errors,

        "manual_review_sample":
            manual_sample,
    }


# ============================================================================
# VALIDATION
# ============================================================================

def validate_input(
    results: list[dict[str, Any]],
) -> None:

    print_header(
        "VALIDATING INPUT"
    )

    print(
        f"Records found: {len(results)}"
    )

    if len(results) != EXPECTED_TOTAL:

        print(
            f"WARNING: Expected {EXPECTED_TOTAL} records "
            f"but found {len(results)}."
        )

    required_fields = [
        "problem",
        "reference_answer",
        "model_answer",
        "model_solution",
        "mathematical_correct",
        "strict_correct",
    ]

    field_counts: Counter[str] = Counter()

    for result in results:

        for field in required_fields:

            if field in result:
                field_counts[field] += 1

    print()

    for field in required_fields:

        count = field_counts[field]

        print(
            f"{field:<25} "
            f"{count}/{len(results)}"
        )

    print()

    missing_critical = [
        field
        for field in required_fields
        if field_counts[field] == 0
    ]

    if missing_critical:

        raise ValueError(
            "Critical fields are completely missing: "
            + ", ".join(
                missing_critical
            )
        )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Analyze existing Gemma 3 MATH-500 results "
            "without rerunning the model."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=(
            "Existing Gemma 3 MATH-500 JSON."
        ),
    )

    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help=(
            "Output JSON analysis report."
        ),
    )

    parser.add_argument(
        "--csv-output",
        type=Path,
        default=DEFAULT_CSV_OUTPUT,
        help=(
            "Output CSV containing mathematical errors."
        ),
    )

    parser.add_argument(
        "--txt-output",
        type=Path,
        default=DEFAULT_TXT_OUTPUT,
        help=(
            "Output human-readable text report."
        ),
    )

    parser.add_argument(
        "--review-per-category",
        type=int,
        default=5,
        help=(
            "Number of low-confidence examples selected "
            "per category for manual review."
        ),
    )

    args = parser.parse_args()

    if args.review_per_category < 1:

        parser.error(
            "--review-per-category must be at least 1."
        )

    # ------------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------------

    print_header(
        "GEMMA 3 MATH-500 ERROR ANALYSIS"
    )

    print(
        "POST-HOC ANALYSIS ONLY"
    )

    print(
        "No Ollama calls will be made."
    )

    print(
        "Gemma 3 will NOT be rerun."
    )

    print(
        "The original evaluation JSON will NOT be modified."
    )

    print()

    print(
        f"Input: {args.input}"
    )

    # ------------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------------

    metadata, results = load_results(
        args.input
    )

    # ------------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------------

    validate_input(
        results
    )

    # ------------------------------------------------------------------------
    # Analyze
    # ------------------------------------------------------------------------

    print_header(
        "ANALYZING ERRORS"
    )

    errors, strict_only = analyze_errors(
        results
    )

    print(
        f"Mathematical errors found: "
        f"{len(errors)}"
    )

    print(
        f"Math-correct / strict-fail: "
        f"{len(strict_only)}"
    )

    # ------------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------------

    print_header(
        "CALCULATING STATISTICS"
    )

    subject_stats = grouped_accuracy(
        results,
        "subject",
    )

    level_stats = grouped_accuracy(
        results,
        "level",
    )

    category_stats = category_statistics(
        errors
    )

    category_subject = category_by_subject(
        errors
    )

    category_level = category_by_level(
        errors
    )

    timing = timing_summary(
        results
    )

    manual_sample = build_manual_review_sample(
        errors,
        per_category=args.review_per_category,
    )

    # ------------------------------------------------------------------------
    # Category distribution
    # ------------------------------------------------------------------------

    print_header(
        "ERROR CATEGORY DISTRIBUTION"
    )

    ranked_categories = sorted(
        category_stats.items(),
        key=lambda pair: (
            -pair[1]["count"],
            pair[0],
        ),
    )

    for category, stats in ranked_categories:

        if stats["count"] == 0:
            continue

        print(
            f"{stats['label']:<45} "
            f"{stats['count']:>4} "
            f"({stats['percentage_of_errors']:>6.2f}%)"
        )

    # ------------------------------------------------------------------------
    # Build report
    # ------------------------------------------------------------------------

    report = build_json_report(
        metadata=metadata,
        results=results,
        errors=errors,
        strict_only=strict_only,
        subject_stats=subject_stats,
        level_stats=level_stats,
        category_stats=category_stats,
        category_subject=category_subject,
        category_level=category_level,
        timing=timing,
        manual_sample=manual_sample,
    )

    # ------------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------------

    args.json_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.json_output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # ------------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------------

    write_csv(
        args.csv_output,
        errors,
    )

    # ------------------------------------------------------------------------
    # TXT
    # ------------------------------------------------------------------------

    write_text_report(
        path=args.txt_output,
        metadata=metadata,
        results=results,
        errors=errors,
        strict_only=strict_only,
        category_stats=category_stats,
        subject_stats=subject_stats,
        level_stats=level_stats,
        timing=timing,
    )

    # ------------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------------

    print_header(
        "ANALYSIS COMPLETE"
    )

    print(
        f"Total records:          {len(results)}"
    )

    print(
        f"Mathematical errors:    {len(errors)}"
    )

    print(
        f"Strict-only failures:   {len(strict_only)}"
    )

    print()

    print(
        "OUTPUT FILES"
    )

    print(
        f"JSON: {args.json_output}"
    )

    print(
        f"CSV:  {args.csv_output}"
    )

    print(
        f"TXT:  {args.txt_output}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "Automatic classifications are heuristic."
    )

    print(
        "Review the generated manual_review_sample "
        "before making strong research claims."
    )

    print()

    print(
        "✓ ERROR ANALYSIS COMPLETE"
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()