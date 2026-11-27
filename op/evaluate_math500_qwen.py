#!/usr/bin/env python3
"""
MATH-500 SLM Evaluator

Features
--------
- Evaluates one Ollama model on MATH-500.
- Mandatory mathematical-equivalence self-test: 20/20 required.
- Mandatory final-answer extraction self-test: 10/10 required.
- Gold/reference answers are NEVER sent to the model.
- Requires explicit numbered mathematical steps.
- Requires a clearly marked "Final Answer:".
- Saves the COMPLETE model solution for every question.
- Displays the COMPLETE model solution for every question.
- Robust answer extraction from explanatory responses.
- Mathematical equivalence is more tolerant than strict text equality.
- Supports:
    * integers
    * decimals
    * fractions
    * nested fractions
    * pi
    * radicals
    * tuples
    * lists
    * sets
    * powers
    * subscripts
    * boxed answers
    * dollar-delimited math
    * \\left / \\right
    * degree notation
- Qwen3 uses think=false.
- Separate mathematical and strict correctness metrics.
- Separate results for all 7 MATH-500 categories.
- Incremental result saving after every question.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import sympy as sp


# =============================================================================
# CONFIGURATION
# =============================================================================

EXPECTED_TOTAL = 500

EXPECTED_CATEGORIES = {
    "Algebra": 124,
    "Intermediate Algebra": 97,
    "Prealgebra": 82,
    "Number Theory": 62,
    "Precalculus": 56,
    "Geometry": 41,
    "Counting & Probability": 38,
}

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MAX_TOKENS = 1200
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 300

RESULTS_DIR = Path("results")


# =============================================================================
# GENERAL TEXT HELPERS
# =============================================================================

def clean_text(value: Any) -> str:
    if value is None:
        return ""

    text = str(value)
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    return text.strip()


def strip_code_fences(text: str) -> str:
    text = clean_text(text)

    text = re.sub(
        r"^\s*```(?:latex|tex|text|math)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\s*```\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    return text.strip()


# =============================================================================
# LATEX GROUP HELPERS
# =============================================================================

def find_matching_brace(
    text: str,
    open_index: int,
) -> Optional[int]:

    if (
        open_index >= len(text)
        or text[open_index] != "{"
    ):
        return None

    depth = 0

    for i in range(
        open_index,
        len(text),
    ):
        if text[i] == "{":
            depth += 1

        elif text[i] == "}":
            depth -= 1

            if depth == 0:
                return i

    return None


def remove_outer_dollars(
    text: str,
) -> str:

    text = text.strip()

    # IMPORTANT:
    # Remove dollar math delimiters wherever they occur.
    #
    # $42$   -> 42
    # $42    -> 42
    # 42$    -> 42
    #
    # A dollar sign is not mathematically meaningful in benchmark answers.
    text = text.replace("$", "")

    return text.strip()


def remove_boxed(
    text: str,
) -> str:

    text = text.strip()

    while True:

        match = re.search(
            r"\\boxed\s*\{",
            text,
        )

        if not match:
            break

        brace_start = match.end() - 1

        brace_end = find_matching_brace(
            text,
            brace_start,
        )

        if brace_end is None:
            break

        inside = text[
            brace_start + 1:
            brace_end
        ]

        text = (
            text[:match.start()]
            + inside
            + text[brace_end + 1:]
        )

    return text


def normalize_fraction_recursive(
    text: str,
) -> str:

    text = text.strip()

    while True:

        match = re.search(
            r"\\frac\s*\{",
            text,
        )

        if not match:
            break

        numerator_open = match.end() - 1

        numerator_end = find_matching_brace(
            text,
            numerator_open,
        )

        if numerator_end is None:
            break

        denominator_start = numerator_end + 1

        while (
            denominator_start < len(text)
            and text[denominator_start].isspace()
        ):
            denominator_start += 1

        if (
            denominator_start >= len(text)
            or text[denominator_start] != "{"
        ):
            break

        denominator_end = find_matching_brace(
            text,
            denominator_start,
        )

        if denominator_end is None:
            break

        numerator = text[
            numerator_open + 1:
            numerator_end
        ]

        denominator = text[
            denominator_start + 1:
            denominator_end
        ]

        numerator = normalize_fraction_recursive(
            numerator
        )

        denominator = normalize_fraction_recursive(
            denominator
        )

        replacement = (
            f"({numerator})/({denominator})"
        )

        text = (
            text[:match.start()]
            + replacement
            + text[denominator_end + 1:]
        )

    return text


def normalize_sqrt_recursive(
    text: str,
) -> str:

    """
    Converts:

        \\sqrt{2}
        -> sqrt(2)

        \\sqrt{\\frac{1}{2}}
        -> sqrt(((1)/(2)))

        \\sqrt{x+1}
        -> sqrt(x+1)
    """

    text = text.strip()

    while True:

        match = re.search(
            r"\\sqrt\s*\{",
            text,
        )

        if not match:
            break

        brace_start = match.end() - 1

        brace_end = find_matching_brace(
            text,
            brace_start,
        )

        if brace_end is None:
            break

        inside = text[
            brace_start + 1:
            brace_end
        ]

        inside = normalize_sqrt_recursive(
            inside
        )

        inside = normalize_fraction_recursive(
            inside
        )

        replacement = (
            f"sqrt({inside})"
        )

        text = (
            text[:match.start()]
            + replacement
            + text[brace_end + 1:]
        )

    return text


def normalize_subscripts(
    text: str,
) -> str:

    # 4210_{5} -> 4210_5
    text = re.sub(
        r"_\s*\{\s*([^{}]+?)\s*\}",
        r"_\1",
        text,
    )

    return text


def normalize_superscripts(
    text: str,
) -> str:

    # x^{2} -> x^2
    text = re.sub(
        r"\^\s*\{\s*([^{}]+?)\s*\}",
        r"^\1",
        text,
    )

    return text


def normalize_degree(
    text: str,
) -> str:

    text = text.replace(
        "°",
        "",
    )

    text = re.sub(
        r"\bdegrees?\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Also handle LaTeX degree notation.
    text = text.replace(
        r"^\circ",
        "",
    )

    text = text.replace(
        r"\circ",
        "",
    )

    text = text.replace(
        r"^{\circ}",
        "",
    )

    return text


def normalize_latex(
    text: str,
) -> str:

    text = clean_text(text)

    # Strip a single pair of outer LaTeX math delimiters.
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2].strip()
    elif text.startswith(r"\[") and text.endswith(r"\]"):
        text = text[2:-2].strip()

    # Normalize simple text answers such as \text{Evelyn}.
    text = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", text)

    if not text:
        return ""

    text = strip_code_fences(text)

    # FIX 1:
    # Remove currency/math dollar signs.
    text = remove_outer_dollars(text)

    # Boxed expressions.
    text = remove_boxed(text)

    # Positioning commands.
    text = text.replace(
        r"\left",
        "",
    )

    text = text.replace(
        r"\right",
        "",
    )

    # Spacing commands.
    for command in (
        r"\,",
        r"\!",
        r"\;",
        r"\:",
        r"\ ",
    ):
        text = text.replace(
            command,
            " ",
        )

    # Fractions first.
    text = normalize_fraction_recursive(
        text
    )

    # FIX 2:
    # Convert sqrt braces into actual function syntax.
    text = normalize_sqrt_recursive(
        text
    )

    # Subscripts and powers.
    text = normalize_subscripts(
        text
    )

    text = normalize_superscripts(
        text
    )

    # Operators.
    text = text.replace(
        r"\cdot",
        "*",
    )

    text = text.replace(
        r"\times",
        "*",
    )

    text = text.replace(
        r"\div",
        "/",
    )

    # Constants.
    text = text.replace(
        r"\pi",
        "pi",
    )

    text = text.replace(
        "π",
        "pi",
    )

    text = text.replace(
        r"\infty",
        "inf",
    )

    text = text.replace(
        "∞",
        "inf",
    )

    # +/-.
    text = text.replace(
        r"\pm",
        "+/-",
    )

    text = text.replace(
        "±",
        "+/-",
    )

    # Text commands.
    text = re.sub(
        r"\\text\s*\{([^{}]*)\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\\mathrm\s*\{([^{}]*)\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\\operatorname\s*\{([^{}]*)\}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    # Quadratic spacing.
    text = re.sub(
        r"\\(?:quad|qquad)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Degree notation.
    text = normalize_degree(
        text
    )

    # Unicode minus.
    text = text.replace(
        "−",
        "-",
    )

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    return text


def strict_normalize(
    text: str,
) -> str:

    text = normalize_latex(
        text
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        "",
        text,
    )

    return text


# =============================================================================
# TOP-LEVEL SPLITTING
# =============================================================================

def split_top_level(
    text: str,
    delimiter: str = ",",
) -> List[str]:

    parts: List[str] = []
    current: List[str] = []

    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0

    for ch in text:

        if ch == "(":
            paren_depth += 1

        elif ch == ")":
            paren_depth -= 1

        elif ch == "[":
            bracket_depth += 1

        elif ch == "]":
            bracket_depth -= 1

        elif ch == "{":
            brace_depth += 1

        elif ch == "}":
            brace_depth -= 1

        if (
            ch == delimiter
            and paren_depth == 0
            and bracket_depth == 0
            and brace_depth == 0
        ):
            parts.append(
                "".join(current).strip()
            )
            current = []

        else:
            current.append(ch)

    if current:
        parts.append(
            "".join(current).strip()
        )

    return parts


# =============================================================================
# SYMPY PARSING
# =============================================================================

def parse_number(
    text: str,
) -> Optional[sp.Expr]:

    text = text.strip()

    if not text:
        return None

    if re.fullmatch(
        r"[+-]?\d+(?:\.\d+)?",
        text,
    ):
        try:
            return sp.Rational(
                text
            )
        except Exception:
            return None

    match = re.fullmatch(
        r"""
        \s*
        ([+-]?\d+(?:\.\d+)?)
        \s*/\s*
        ([+-]?\d+(?:\.\d+)?)
        \s*
        """,
        text,
        flags=re.VERBOSE,
    )

    if match:

        try:

            numerator = sp.Rational(
                match.group(1)
            )

            denominator = sp.Rational(
                match.group(2)
            )

            if denominator == 0:
                return None

            return numerator / denominator

        except Exception:
            return None

    return None


def parse_math_expr(
    text: str,
) -> Optional[sp.Expr]:

    text = normalize_latex(
        text
    )

    if not text:
        return None

    number = parse_number(
        text
    )

    if number is not None:
        return number

    expression = text

    # Powers.
    expression = expression.replace(
        "^",
        "**",
    )

    # Common implicit multiplication.
    expression = re.sub(
        r"(\d)\s*(pi)\b",
        r"\1*\2",
        expression,
    )

    expression = re.sub(
        r"(\d)\s*([A-Za-z])",
        r"\1*\2",
        expression,
    )

    local_dict = {
        "pi": sp.pi,
        "sqrt": sp.sqrt,
        "inf": sp.oo,
        "oo": sp.oo,
        "e": sp.E,
    }

    try:
        return sp.sympify(
            expression,
            locals=local_dict,
            evaluate=True,
        )

    except Exception:
        pass

    try:
        return sp.parse_expr(
            expression,
            local_dict=local_dict,
            evaluate=True,
        )

    except Exception:
        return None


def parse_tuple_or_list(
    text: str,
) -> Optional[List[sp.Expr]]:

    text = normalize_latex(
        text
    ).strip()

    if len(text) < 2:
        return None

    if (
        text.startswith("(")
        and text.endswith(")")
    ):
        inside = text[1:-1].strip()

    elif (
        text.startswith("[")
        and text.endswith("]")
    ):
        inside = text[1:-1].strip()

    else:
        return None

    parts = split_top_level(
        inside,
        ",",
    )

    if len(parts) < 2:
        return None

    values: List[sp.Expr] = []

    for part in parts:

        value = parse_math_expr(
            part
        )

        if value is None:
            return None

        values.append(value)

    return values


def parse_set(
    text: str,
) -> Optional[List[sp.Expr]]:

    text = normalize_latex(
        text
    ).strip()

    if (
        not text.startswith("{")
        or not text.endswith("}")
    ):
        return None

    inside = text[1:-1].strip()

    if not inside:
        return []

    parts = split_top_level(
        inside,
        ",",
    )

    values: List[sp.Expr] = []

    for part in parts:

        value = parse_math_expr(
            part
        )

        if value is None:
            return None

        values.append(value)

    return values


# =============================================================================
# MATHEMATICAL EQUALITY
# =============================================================================

def sympy_equal(
    a: sp.Expr,
    b: sp.Expr,
) -> bool:

    try:

        simplified = sp.simplify(
            a - b
        )

        if simplified == 0:
            return True

    except Exception:
        pass

    try:

        result = a.equals(b)

        if result is True:
            return True

    except Exception:
        pass

    try:

        av = complex(
            sp.N(a, 40)
        )

        bv = complex(
            sp.N(b, 40)
        )

        return abs(av - bv) < 1e-10

    except Exception:
        return False


def compare_tuples(
    model_values: List[sp.Expr],
    reference_values: List[sp.Expr],
) -> bool:

    if len(model_values) != len(
        reference_values
    ):
        return False

    return all(
        sympy_equal(
            model_value,
            reference_value,
        )
        for model_value, reference_value
        in zip(
            model_values,
            reference_values,
        )
    )


def compare_sets(
    model_values: List[sp.Expr],
    reference_values: List[sp.Expr],
) -> bool:

    if len(model_values) != len(
        reference_values
    ):
        return False

    used = [
        False
        for _ in reference_values
    ]

    for model_value in model_values:

        found = False

        for index, reference_value in enumerate(
            reference_values
        ):

            if used[index]:
                continue

            if sympy_equal(
                model_value,
                reference_value,
            ):
                used[index] = True
                found = True
                break

        if not found:
            return False

    return True


def mathematical_equal(
    model: str,
    reference: str,
) -> bool:

    model = clean_text(
        model
    )

    reference = clean_text(
        reference
    )

    if not model or not reference:
        return False

    # Fast exact normalized comparison.
    if (
        strict_normalize(model)
        == strict_normalize(reference)
    ):
        return True

    model_norm = normalize_latex(
        model
    )

    reference_norm = normalize_latex(
        reference
    )

    # Tuple/list comparison MUST happen before
    # any attempt to remove outer parentheses.
    model_tuple = parse_tuple_or_list(
        model_norm
    )

    reference_tuple = parse_tuple_or_list(
        reference_norm
    )

    if (
        model_tuple is not None
        and reference_tuple is not None
    ):
        return compare_tuples(
            model_tuple,
            reference_tuple,
        )

    # Set comparison.
    model_set = parse_set(
        model_norm
    )

    reference_set = parse_set(
        reference_norm
    )

    if (
        model_set is not None
        and reference_set is not None
    ):
        return compare_sets(
            model_set,
            reference_set,
        )

    # Ordinary expression comparison.
    model_expr = parse_math_expr(
        model_norm
    )

    reference_expr = parse_math_expr(
        reference_norm
    )

    if (
        model_expr is not None
        and reference_expr is not None
    ):
        if sympy_equal(
            model_expr,
            reference_expr,
        ):
            return True

    # Equation comparison.
    if (
        "=" in model_norm
        and "=" in reference_norm
    ):

        model_left, model_right = (
            model_norm.split(
                "=",
                1,
            )
        )

        reference_left, reference_right = (
            reference_norm.split(
                "=",
                1,
            )
        )

        if (
            mathematical_equal(
                model_left,
                reference_left,
            )
            and
            mathematical_equal(
                model_right,
                reference_right,
            )
        ):
            return True

    return False


def strict_equal(
    model: str,
    reference: str,
) -> bool:

    if not model or not reference:
        return False

    return (
        strict_normalize(model)
        == strict_normalize(reference)
    )


# =============================================================================
# ANSWER EXTRACTION
# =============================================================================

def clean_answer_candidate(
    text: str,
) -> str:

    text = clean_text(
        text
    )

    if not text:
        return ""

    text = strip_code_fences(
        text
    )

    # IMPORTANT:
    # Only remove a hyphen when it is clearly a bullet.
    #
    # "- 11/4"  -> "11/4"
    # "-11/4"   -> "-11/4"
    #
    # This fixes negative answers.
    text = re.sub(
        r"^\s*[-*•]\s+",
        "",
        text,
    )

    # Remove dollar delimiters.
    text = remove_outer_dollars(
        text
    )

    # Remove trailing sentence punctuation,
    # but NEVER remove a leading minus.
    text = re.sub(
        r"(?<=[A-Za-z0-9)\]}])"
        r"\s*[.!?]+$",
        "",
        text,
    ).strip()

    return text


def extract_from_conclusion(
    line: str,
) -> Optional[str]:

    line = clean_text(
        line
    )

    if not line:
        return None

    # Example:
    # 196 has 9 positive whole-number divisors.
    match = re.search(
        r"\bhas\s+"
        r"([+-]?\d+(?:\.\d+)?)"
        r"\s+"
        r"(?:positive\s+)?"
        r"(?:whole[-\s]?number\s+)?"
        r"divisors?\b",
        line,
        flags=re.IGNORECASE,
    )

    if match:

        return clean_answer_candidate(
            match.group(1)
        )

    patterns = [
        r"\bthe\s+answer\s+is\s+(.+)$",
        r"\bthe\s+final\s+answer\s+is\s+(.+)$",
        r"\bthe\s+result\s+is\s+(.+)$",
        r"\bthe\s+value\s+is\s+(.+)$",
        r"\btherefore\s*,?\s*"
        r"(?:the\s+)?answer\s+is\s+(.+)$",
        r"\bhence\s*,?\s*"
        r"(?:the\s+)?answer\s+is\s+(.+)$",
        r"\bthus\s*,?\s*"
        r"(?:the\s+)?answer\s+is\s+(.+)$",
        r"\bso\s*,?\s*"
        r"(?:the\s+)?answer\s+is\s+(.+)$",
        r"\btherefore\s*,?\s*(.+)$",
        r"\bhence\s*,?\s*(.+)$",
        r"\bthus\s*,?\s*(.+)$",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            line,
            flags=re.IGNORECASE,
        )

        if match:

            candidate = clean_answer_candidate(
                match.group(1)
            )

            if candidate:
                return candidate

    return None


def extract_final_answer(response: str) -> tuple[str, str]:
    """Extract a defensible final answer without guessing from reasoning."""
    text = str(response or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        return "", "empty"

    # Prefer explicit answer labels, using the last matching occurrence.
    patterns = [
        r"(?im)^\s*(?:\#{1,6}\s*)?Final\s+Answer\s*[:\-]\s*(.+?)\s*$",
        r"(?im)^\s*Final\s+Result\s*[:\-]\s*(.+?)\s*$",
        r"(?im)^\s*Answer\s*[:\-]\s*(.+?)\s*$",
        r"(?im)^\s*Result\s*[:\-]\s*(.+?)\s*$",
    ]

    for pattern in patterns:
        matches = list(re.finditer(pattern, text))
        if matches:
            candidate = clean_answer_candidate(matches[-1].group(1))
            if candidate:
                return candidate, "explicit_answer_label"

    # Extract the last boxed answer, supporting nested braces.
    for match in reversed(list(re.finditer(r"\\boxed\s*\{", text))):
        opening = text.find("{", match.start())
        depth = 0
        for index in range(opening, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    candidate = clean_answer_candidate(text[opening + 1:index])
                    if candidate:
                        return candidate, "boxed_answer"
                    break

    # Recognize explicit answer statements, not arbitrary conclusions.
    conclusion_patterns = [
        r"(?i)\b(?:the\s+)?final\s+answer\s+is\s*[:\-]?\s*(.+?)\s*[.!]?$",
        r"(?i)\bthe\s+answer\s+is\s*[:\-]?\s*(.+?)\s*[.!]?$",
        r"(?i)\bthe\s+result\s+is\s*[:\-]?\s*(.+?)\s*[.!]?$",
        r"(?i)\bthe\s+value\s+is\s*[:\-]?\s*(.+?)\s*[.!]?$",
        r"(?i)\banswer\s+is\s*[:\-]?\s*(.+?)\s*[.!]?$",
    ]

    for line in reversed(lines):
        divisor_match = re.search(
            r"\bhas\s+(\d+)\s+positive\s+whole-number\s+divisors?\b",
            line,
            flags=re.IGNORECASE,
        )
        if divisor_match:
            return divisor_match.group(1), "divisor_count"

        for pattern in conclusion_patterns:
            match = re.search(pattern, line)
            if match:
                candidate = clean_answer_candidate(match.group(1))
                if candidate and len(candidate) <= 150:
                    return candidate, "explicit_conclusion"

    # Preserve the existing short-name conclusion test.
    for line in reversed(lines):
        match = re.fullmatch(
            r"(?i)hence\s*,?\s+([A-Za-z][A-Za-z0-9_-]{0,39})[.!]?",
            line,
        )
        if match:
            return clean_answer_candidate(match.group(1)), "short_hence_answer"

    # These words strongly suggest reasoning rather than a standalone answer.
    prose_pattern = re.compile(
        r"\b(?:therefore|because|which|means|substituting|"
        r"let|where|since|we|then|thus|hence|answer|result|"
        r"so|must|divisible|positive|integer|suppose|consider|"
        r"notice|clearly|first|next|finally|this|these|"
        r"equation|expression|step|back)\b",
        flags=re.IGNORECASE,
    )

    def is_standalone_candidate(value: str) -> bool:
        value = value.strip()
        if not value or len(value) > 150 or value.endswith(":"):
            return False
        if prose_pattern.search(value):
            return False
        # Reject sentence-like text rather than extracting part of it.
        if re.search(r"[.!?]\s+[A-Za-z]", value):
            return False
        return True

    # A one-line response is accepted only if it looks like a standalone answer.
    if len(lines) == 1:
        candidate = clean_answer_candidate(lines[0])
        if is_standalone_candidate(candidate):
            return candidate, "single_line_answer"

    # Otherwise, only accept the last line if it is a clean mathematical expression.
    candidate = clean_answer_candidate(lines[-1])
    looks_mathematical = bool(
        re.search(r"\d|[=+\-*/^_{}\\√π∞∑∫<>]", candidate)
    )

    if (
        is_standalone_candidate(candidate)
        and looks_mathematical
    ):
        return candidate, "last_math_expression"

    # Do not guess when no defensible final answer is present.
    return "", "no_confident_answer"

def run_self_test() -> bool:

    print("=" * 80)
    print(
        "NORMALIZATION / ANSWER-COMPARISON "
        "SELF-TEST"
    )
    print("=" * 80)

    tests = [
        (
            "integer vs dollar",
            "42",
            "$42",
            True,
        ),
        (
            "subscript braces",
            r"4210_{5}",
            "4210_5",
            True,
        ),
        (
            "subscript with dollars",
            r"$4210_{5}$",
            "4210_5",
            True,
        ),
        (
            "simple fraction",
            r"\frac{3}{4}",
            "0.75",
            True,
        ),
        (
            "nested fraction",
            r"\frac{\frac{1}{2}}{3}",
            r"\frac{1}{6}",
            True,
        ),
        (
            "decimal fraction",
            "0.5",
            r"\frac{1}{2}",
            True,
        ),
        (
            "pi formatting",
            r"\frac{\pi}{2}",
            r"\frac{\pi}{2}",
            True,
        ),
        (
            "boxed answer",
            r"\boxed{42}",
            "42",
            True,
        ),
        (
            "tuple",
            "(3, pi/2)",
            r"\left( 3, \frac{\pi}{2} \right)",
            True,
        ),
        (
            "tuple with nested fraction",
            r"(1,\frac{2}{3})",
            "(1, 0.6666666666666667)",
            True,
        ),
        (
            "set order independent",
            "{1,2,3}",
            "{3,1,2}",
            True,
        ),
        (
            "set with fractions",
            r"{\frac{1}{2},2}",
            "{2,0.5}",
            True,
        ),
        (
            "radical",
            r"\sqrt{2}",
            "sqrt(2)",
            True,
        ),
        (
            "equivalent algebra",
            "2*x + 3*x",
            "5*x",
            True,
        ),
        (
            "negative number",
            "-5",
            r"-\frac{5}{1}",
            True,
        ),
        (
            "power braces",
            "2^{3}",
            "8",
            True,
        ),
        (
            "degree notation",
            "180°",
            "180",
            True,
        ),
        (
            "different values",
            "42",
            "43",
            False,
        ),
        (
            "different fractions",
            r"\frac{1}{2}",
            r"\frac{2}{3}",
            False,
        ),
        (
            "different tuples",
            "(1,2)",
            "(1,3)",
            False,
        ),
    ]

    passed = 0

    for index, (
        name,
        model,
        reference,
        expected,
    ) in enumerate(
        tests,
        start=1,
    ):

        result = mathematical_equal(
            model,
            reference,
        )

        if result == expected:
            mark = "✓"
            passed += 1
        else:
            mark = "✗"

        print(
            f"{mark} {index:02d}. "
            f"{name:<30} "
            f"result={result} "
            f"expected={expected}"
        )

    print("-" * 80)

    print(
        f"SELF-TEST RESULT: "
        f"{passed}/{len(tests)}"
    )

    comparison_passed = (
        passed == len(tests)
    )

    # =========================================================================
    # EXTRACTION SELF-TEST
    # =========================================================================

    print()
    print("=" * 80)
    print(
        "FINAL-ANSWER EXTRACTION SELF-TEST"
    )
    print("=" * 80)

    extraction_tests = [
        (
            "plain number",
            "42",
            "42",
        ),
        (
            "final answer label",
            "Final Answer: 42",
            "42",
        ),
        (
            "fraction final answer",
            r"Final Answer: \frac{14}{3}",
            r"\frac{14}{3}",
        ),
        (
            "sentence numeric answer",
            "196 has 9 positive whole-number divisors.",
            "9",
        ),
        (
            "therefore numeric",
            "Therefore, the answer is 9.",
            "9",
        ),
        (
            "hence word answer",
            "Hence, Evelyn.",
            "Evelyn",
        ),
        (
            "boxed answer",
            r"\boxed{\frac{14}{3}}",
            r"\frac{14}{3}",
        ),
        (
            "steps plus final",
            """
Step 1: Calculate 2 + 2.
Step 2: 2 + 2 = 4.
Final Answer: 4
""",
            "4",
        ),
        (
            "answer label",
            "Answer: Carla",
            "Carla",
        ),
        (
            "negative result",
            r"Result: -\frac{11}{4}",
            r"-\frac{11}{4}",
        ),
    ]

    extraction_passed = 0

    for index, (
        name,
        response,
        expected,
    ) in enumerate(
        extraction_tests,
        start=1,
    ):

        extracted, method = (
            extract_final_answer(
                response
            )
        )

        correct = (
            mathematical_equal(
                extracted,
                expected,
            )
            or
            strict_equal(
                extracted,
                expected,
            )
        )

        if correct:
            mark = "✓"
            extraction_passed += 1
        else:
            mark = "✗"

        print(
            f"{mark} {index:02d}. "
            f"{name:<30} "
            f"extracted={extracted!r} "
            f"expected={expected!r} "
            f"method={method}"
        )

    print("-" * 80)

    print(
        f"EXTRACTION SELF-TEST: "
        f"{extraction_passed}/"
        f"{len(extraction_tests)}"
    )

    extraction_ok = (
        extraction_passed
        == len(extraction_tests)
    )

    print("=" * 80)

    if (
        comparison_passed
        and extraction_ok
    ):

        print(
            f"TOTAL SELF-TEST: "
            f"{passed + extraction_passed}/"
            f"{len(tests) + len(extraction_tests)}"
        )

        print(
            "✓ COMPARISON SELF-TEST PASSED 20/20"
        )

        print(
            "✓ EXTRACTION SELF-TEST PASSED 10/10"
        )

        print(
            "✓ Evaluation may proceed."
        )

        return True

    print(
        f"TOTAL SELF-TEST: "
        f"{passed + extraction_passed}/"
        f"{len(tests) + len(extraction_tests)}"
    )

    print(
        "✗ SELF-TEST FAILED"
    )

    print(
        "✗ Evaluation will NOT proceed."
    )

    return False


# =============================================================================
# DATASET
# =============================================================================

def load_dataset(
    dataset_path: Path,
) -> List[Dict[str, Any]]:

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: "
            f"{dataset_path.resolve()}"
        )

    with dataset_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            "Dataset must contain a JSON list."
        )

    return data


def validate_dataset(
    data: List[Dict[str, Any]],
) -> None:

    print("=" * 80)
    print("DATASET VALIDATION")
    print("=" * 80)

    print(
        f"Number of questions: {len(data)}"
    )

    category_counts = Counter(
        str(
            question.get(
                "subject",
                "",
            )
        )
        for question in data
    )

    print()
    print("Categories:")

    for category, expected in (
        EXPECTED_CATEGORIES.items()
    ):

        actual = category_counts.get(
            category,
            0,
        )

        print(
            f"  {category:<25}"
            f"{actual}"
        )

        if actual != expected:

            raise ValueError(
                f"Category count mismatch: "
                f"{category}: expected "
                f"{expected}, got {actual}"
            )

    if len(data) != EXPECTED_TOTAL:

        raise ValueError(
            f"Expected exactly "
            f"{EXPECTED_TOTAL} questions, "
            f"got {len(data)}"
        )

    required_fields = {
        "benchmark_index",
        "problem",
        "solution",
        "answer",
        "subject",
        "level",
        "unique_id",
    }

    for index, question in enumerate(
        data,
        start=1,
    ):

        if not isinstance(
            question,
            dict,
        ):
            raise ValueError(
                f"Question {index} "
                f"is not an object."
            )

        missing = (
            required_fields
            - set(question.keys())
        )

        if missing:

            raise ValueError(
                f"Question {index} is missing "
                f"fields: {sorted(missing)}"
            )

        if not clean_text(
            question.get("problem")
        ):

            raise ValueError(
                f"Question {index} has "
                f"an empty problem."
            )

        if not clean_text(
            question.get("answer")
        ):

            raise ValueError(
                f"Question {index} has "
                f"an empty reference answer."
            )

    print()
    print(
        "✓ Dataset structure valid."
    )

    print(
        f"✓ Exactly {EXPECTED_TOTAL} questions."
    )

    print(
        "✓ All 7 category counts match."
    )


# =============================================================================
# PROMPT
# =============================================================================

def build_prompt(
    problem: str,
) -> str:

    return f"""
Solve the following mathematical problem yourself.

IMPORTANT INSTRUCTIONS:

1. Do NOT use a reference answer.
2. Do NOT guess the answer.
3. Show the mathematical solution explicitly.
4. Use numbered steps:
   Step 1:
   Step 2:
   Step 3:
   etc.
5. Include the important calculations.
6. Keep the solution focused and concise.
7. At the end, provide exactly one final-answer line.
8. The final line MUST have this exact format:

Final Answer: <answer>

9. Do not put any explanation after the Final Answer line.

Problem:
{problem}
""".strip()


# =============================================================================
# OLLAMA
# =============================================================================

def check_ollama(
    ollama_url: str,
) -> bool:

    tags_url = ollama_url.replace(
        "/api/chat",
        "/api/tags",
    )

    try:

        response = requests.get(
            tags_url,
            timeout=15,
        )

        response.raise_for_status()

        return True

    except Exception:

        return False


def call_ollama(
    model: str,
    problem: str,
    ollama_url: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
) -> Tuple[str, Optional[str], float]:

    prompt = build_prompt(
        problem
    )

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": False,

        # Qwen3: disable thinking.
        "think": False,

        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    start = time.time()

    try:

        response = requests.post(
            ollama_url,
            json=payload,
            timeout=timeout,
        )

        elapsed = (
            time.time()
            - start
        )

        response.raise_for_status()

        data = response.json()

        content = (
            data
            .get("message", {})
            .get("content", "")
        )

        if content is None:
            content = ""

        content = clean_text(
            content
        )

        if not content:

            return (
                "",
                "Empty model response",
                elapsed,
            )

        return (
            content,
            None,
            elapsed,
        )

    except requests.exceptions.Timeout:

        elapsed = (
            time.time()
            - start
        )

        return (
            "",
            f"Request timeout after "
            f"{timeout} seconds",
            elapsed,
        )

    except requests.exceptions.RequestException as exc:

        elapsed = (
            time.time()
            - start
        )

        return (
            "",
            f"API error: {exc}",
            elapsed,
        )

    except json.JSONDecodeError as exc:

        elapsed = (
            time.time()
            - start
        )

        return (
            "",
            f"Invalid JSON response: {exc}",
            elapsed,
        )

    except Exception as exc:

        elapsed = (
            time.time()
            - start
        )

        return (
            "",
            f"Runtime error: {exc}",
            elapsed,
        )


# =============================================================================
# RESPONSE VALIDATION
# =============================================================================

def looks_truncated(
    response: str,
    extracted_answer: str,
) -> bool:

    response = clean_text(
        response
    )

    if not response:
        return True

    if re.search(
        r"(?im)^\s*Final\s+Answer\s*:",
        response,
    ):
        return False

    if response.endswith(
        (
            "...",
            "…",
            "\\",
            "=",
            "+",
            "-",
            "*",
            "/",
        )
    ):
        return True

    for opening, closing in (
        ("(", ")"),
        ("[", "]"),
        ("{", "}"),
    ):

        if response.count(opening) > response.count(
            closing
        ):
            return True

    if (
        len(response) > 1000
        and not extracted_answer
    ):
        return True

    return False


# =============================================================================
# DISPLAY
# =============================================================================

def display_solution(
    benchmark_index: Any,
    category: str,
    raw_response: str,
    extracted_answer: str,
    extraction_method: str,
    reference: str,
    mathematical_correct: bool,
    strict_correct: bool,
) -> None:

    print()
    print("=" * 100)

    print(
        f"Q{benchmark_index} | "
        f"{category}"
    )

    print("=" * 100)

    print()
    print(
        "COMPLETE MODEL SOLUTION:"
    )

    print("-" * 100)

    if raw_response:
        print(raw_response)
    else:
        print(
            "[EMPTY MODEL RESPONSE]"
        )

    print("-" * 100)

    print(
        f"Extracted Final Answer: "
        f"{extracted_answer!r}"
    )

    print(
        f"Reference Answer:       "
        f"{reference!r}"
    )

    print(
        f"Extraction Method:      "
        f"{extraction_method}"
    )

    print(
        "Mathematical Correct:   "
        + (
            "YES ✓"
            if mathematical_correct
            else "NO ✗"
        )
    )

    print(
        "Strict Correct:         "
        + (
            "YES ✓"
            if strict_correct
            else "NO ✗"
        )
    )

    print("=" * 100)


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(
    data: List[Dict[str, Any]],
    model: str,
    ollama_url: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    limit: Optional[int],
    output_path: Path,
    dataset_path: Path,
) -> None:

    if limit is not None:

        if limit <= 0:
            raise ValueError(
                "--limit must be greater than 0."
            )

        questions = data[:limit]

        print()
        print(
            f"TEST MODE: evaluating only "
            f"{len(questions)} question(s)."
        )

    else:

        questions = data

    print()
    print("=" * 80)
    print("CHECKING OLLAMA")
    print("=" * 80)

    if not check_ollama(
        ollama_url
    ):

        raise RuntimeError(
            f"Ollama is not reachable at "
            f"{ollama_url}"
        )

    print(
        "✓ Ollama is reachable."
    )

    print()
    print("=" * 80)
    print("STARTING EVALUATION")
    print("=" * 80)

    print()
    print(
        "Gold answers are NOT included in prompts."
    )

    print(
        "Qwen3 thinking is disabled with think=false."
    )

    print(
        "Numbered mathematical steps are REQUIRED."
    )

    print(
        "Complete model solution is displayed."
    )

    print(
        "Complete model solution is saved."
    )

    print(
        "Only the extracted final answer is scored."
    )

    results: List[
        Dict[str, Any]
    ] = []

    category_stats = defaultdict(
        lambda: {
            "n": 0,
            "math_correct": 0,
            "strict_correct": 0,
        }
    )

    level_stats = defaultdict(
        lambda: {
            "n": 0,
            "math_correct": 0,
            "strict_correct": 0,
        }
    )

    incorrect_questions: List[
        Dict[str, Any]
    ] = []

    math_correct_count = 0
    strict_correct_count = 0
    truncated_count = 0
    runtime_error_count = 0

    start_total = time.time()

    for position, question in enumerate(
        questions,
        start=1,
    ):

        benchmark_index = question.get(
            "benchmark_index",
            position,
        )

        category = clean_text(
            question.get(
                "subject",
                "",
            )
        )

        level = str(
            question.get(
                "level",
                "",
            )
        )

        problem = clean_text(
            question.get(
                "problem",
                "",
            )
        )

        reference = clean_text(
            question.get(
                "answer",
                "",
            )
        )

        print()
        print(
            f"[{position:3d}/{len(questions):3d}] "
            f"Q {benchmark_index:3} "
            f"{category:<25}",
            end=" ",
            flush=True,
        )

        (
            raw_response,
            api_error,
            elapsed,
        ) = call_ollama(
            model=model,
            problem=problem,
            ollama_url=ollama_url,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )

        (
            extracted_answer,
            extraction_method,
        ) = extract_final_answer(
            raw_response
        )

        truncated = looks_truncated(
            raw_response,
            extracted_answer,
        )

        mathematical_correct = (
            mathematical_equal(
                extracted_answer,
                reference,
            )
        )

        strict_correct = (
            strict_equal(
                extracted_answer,
                reference,
            )
        )

        if api_error:
            runtime_error_count += 1

        if (
            truncated
            and not api_error
        ):
            truncated_count += 1

        if mathematical_correct:
            math_correct_count += 1

        if strict_correct:
            strict_correct_count += 1

        category_stats[
            category
        ]["n"] += 1

        if mathematical_correct:
            category_stats[
                category
            ]["math_correct"] += 1

        if strict_correct:
            category_stats[
                category
            ]["strict_correct"] += 1

        level_stats[
            level
        ]["n"] += 1

        if mathematical_correct:
            level_stats[
                level
            ]["math_correct"] += 1

        if strict_correct:
            level_stats[
                level
            ]["strict_correct"] += 1

        if not mathematical_correct:

            incorrect_questions.append(
                {
                    "benchmark_index":
                        benchmark_index,
                    "category":
                        category,
                    "level":
                        level,
                    "reference":
                        reference,
                    "model_extracted":
                        extracted_answer,
                    "model_solution":
                        raw_response,
                    "extraction_method":
                        extraction_method,
                    "api_error":
                        api_error,
                    "truncated":
                        truncated,
                }
            )

        if api_error:
            status = "ERROR"

        elif mathematical_correct:
            status = "✓"

        else:
            status = "✗"

        print(
            f"{status} "
            f"Model={extracted_answer!r} "
            f"Reference={reference!r} "
            f"time={elapsed:.2f}s"
        )

        result = {
            "position": position,
            "benchmark_index":
                benchmark_index,
            "unique_id":
                question.get(
                    "unique_id"
                ),
            "category":
                category,
            "level":
                question.get(
                    "level"
                ),
            "problem":
                problem,
            "reference_answer":
                reference,
            "model_solution":
                raw_response,
            "model_extracted_answer":
                extracted_answer,
            "extraction_method":
                extraction_method,
            "mathematical_correct":
                mathematical_correct,
            "strict_correct":
                strict_correct,
            "truncated":
                truncated,
            "api_error":
                api_error,
            "elapsed_seconds":
                elapsed,
        }

        results.append(
            result
        )

        # Incremental save.
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        partial_payload = {
            "status":
                "in_progress",
            "evaluation": {
                "model":
                    model,
                "ollama_url":
                    ollama_url,
                "dataset":
                    str(
                        dataset_path.resolve()
                    ),
                "max_tokens":
                    max_tokens,
                "temperature":
                    temperature,
                "think":
                    False,
                "steps_required":
                    True,
                "questions_evaluated":
                    len(results),
                "total_questions":
                    len(data),
            },
            "results":
                results,
        }

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                partial_payload,
                f,
                indent=2,
                ensure_ascii=False,
            )

        display_solution(
            benchmark_index=
                benchmark_index,
            category=
                category,
            raw_response=
                raw_response,
            extracted_answer=
                extracted_answer,
            extraction_method=
                extraction_method,
            reference=
                reference,
            mathematical_correct=
                mathematical_correct,
            strict_correct=
                strict_correct,
        )

    total_time = (
        time.time()
        - start_total
    )

    n = len(questions)

    math_percent = (
        100.0
        * math_correct_count
        / n
        if n
        else 0.0
    )

    strict_percent = (
        100.0
        * strict_correct_count
        / n
        if n
        else 0.0
    )

    average_time = (
        total_time / n
        if n
        else 0.0
    )

    # =========================================================================
    # FINAL RESULTS
    # =========================================================================

    print()
    print("=" * 90)
    print("FINAL RESULTS")
    print("=" * 90)

    print(
        f"Questions evaluated:       {n}"
    )

    print(
        f"Mathematical correctness:  "
        f"{math_correct_count}/{n} "
        f"({math_percent:.2f}%)"
    )

    print(
        f"Strict correctness:        "
        f"{strict_correct_count}/{n} "
        f"({strict_percent:.2f}%)"
    )

    print(
        f"Total evaluation time:     "
        f"{total_time:.2f} seconds"
    )

    print(
        f"Average time/question:     "
        f"{average_time:.2f} seconds"
    )

    # =========================================================================
    # CATEGORY RESULTS
    # =========================================================================

    print()
    print("=" * 90)
    print("CATEGORY RESULTS")
    print("=" * 90)

    print(
        f"{'Category':<28}"
        f"{'N':>5}"
        f"{'Math Correct':>17}"
        f"{'Math %':>10}"
        f"{'Strict Correct':>18}"
        f"{'Strict %':>11}"
    )

    print("-" * 90)

    for category in EXPECTED_CATEGORIES:

        stats = category_stats[
            category
        ]

        category_n = stats["n"]
        category_math = (
            stats["math_correct"]
        )
        category_strict = (
            stats["strict_correct"]
        )

        category_math_percent = (
            100.0
            * category_math
            / category_n
            if category_n
            else 0.0
        )

        category_strict_percent = (
            100.0
            * category_strict
            / category_n
            if category_n
            else 0.0
        )

        print(
            f"{category:<28}"
            f"{category_n:>5}"
            f"{category_math:>17}"
            f"{category_math_percent:>10.2f}%"
            f"{category_strict:>18}"
            f"{category_strict_percent:>11.2f}%"
        )

    print("-" * 90)

    print(
        f"{'TOTAL':<28}"
        f"{n:>5}"
        f"{math_correct_count:>17}"
        f"{math_percent:>10.2f}%"
        f"{strict_correct_count:>18}"
        f"{strict_percent:>11.2f}%"
    )

    # =========================================================================
    # LEVEL RESULTS
    # =========================================================================

    print()
    print("=" * 90)
    print("LEVEL RESULTS")
    print("=" * 90)

    print(
        f"{'Level':<20}"
        f"{'N':>5}"
        f"{'Math Correct':>17}"
        f"{'Math %':>10}"
        f"{'Strict Correct':>18}"
        f"{'Strict %':>11}"
    )

    print("-" * 90)

    def level_sort_key(
        value: str,
    ):

        if str(value).isdigit():

            return (
                0,
                int(value),
            )

        return (
            1,
            str(value),
        )

    for level in sorted(
        level_stats,
        key=level_sort_key,
    ):

        stats = level_stats[
            level
        ]

        level_n = stats["n"]

        level_math = (
            stats["math_correct"]
        )

        level_strict = (
            stats["strict_correct"]
        )

        level_math_percent = (
            100.0
            * level_math
            / level_n
            if level_n
            else 0.0
        )

        level_strict_percent = (
            100.0
            * level_strict
            / level_n
            if level_n
            else 0.0
        )

        print(
            f"{level:<20}"
            f"{level_n:>5}"
            f"{level_math:>17}"
            f"{level_math_percent:>10.2f}%"
            f"{level_strict:>18}"
            f"{level_strict_percent:>11.2f}%"
        )

    # =========================================================================
    # ERROR SUMMARY
    # =========================================================================

    print()
    print("=" * 90)
    print("ERROR SUMMARY")
    print("=" * 90)

    print(
        f"Mathematically incorrect: "
        f"{n - math_correct_count}"
    )

    print(
        f"Truncated responses:      "
        f"{truncated_count}"
    )

    print(
        f"API/runtime errors:       "
        f"{runtime_error_count}"
    )

    # =========================================================================
    # FIRST INCORRECT QUESTIONS
    # =========================================================================

    if incorrect_questions:

        print()
        print("-" * 90)
        print(
            "FIRST INCORRECT QUESTIONS"
        )
        print("-" * 90)

        for item in incorrect_questions[:20]:

            print(
                f"Q{item['benchmark_index']}: "
                f"{item['category']}"
            )

            print(
                f"  Reference: "
                f"{item['reference']}"
            )

            print(
                f"  Extracted: "
                f"{item['model_extracted']!r}"
            )

            print(
                f"  Extraction: "
                f"{item['extraction_method']}"
            )

            print(
                "  Full model response:"
            )

            print(
                item["model_solution"]
                if item["model_solution"]
                else "  [EMPTY]"
            )

            print()

    # =========================================================================
    # FINAL JSON
    # =========================================================================

    final_payload = {
        "status":
            "complete",

        "evaluation": {
            "model":
                model,
            "ollama_url":
                ollama_url,
            "dataset":
                str(
                    dataset_path.resolve()
                ),
            "max_tokens":
                max_tokens,
            "temperature":
                temperature,
            "think":
                False,
            "steps_required":
                True,
            "questions_evaluated":
                n,
            "total_questions_in_dataset":
                len(data),
            "limit":
                limit,
            "total_evaluation_time_seconds":
                total_time,
            "average_time_per_question_seconds":
                average_time,
        },

        "summary": {
            "mathematical_correct":
                math_correct_count,
            "mathematical_accuracy_percent":
                math_percent,
            "strict_correct":
                strict_correct_count,
            "strict_accuracy_percent":
                strict_percent,
            "truncated_responses":
                truncated_count,
            "api_runtime_errors":
                runtime_error_count,
        },

        "expected_categories":
            EXPECTED_CATEGORIES,

        "category_results":
            dict(category_stats),

        "level_results":
            dict(level_stats),

        "incorrect_questions":
            incorrect_questions,

        "results":
            results,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_payload,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print(
        f"Detailed results saved to: "
        f"{output_path}"
    )

    print()
    print("=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an Ollama SLM "
            "on MATH-500."
        )
    )

    parser.add_argument(
        "--model",
        choices=["qwen3:8b"],
        default="qwen3:8b",
        help="Qwen evaluator is restricted to qwen3:8b.",
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help=(
            "Path to MATH-500 JSON dataset."
        ),
    )

    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=(
            "Ollama API URL."
        ),
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=(
            "Maximum generated tokens."
        ),
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=(
            "Sampling temperature."
        ),
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=(
            "Timeout per question."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Evaluate only the first N "
            "questions."
        ),
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Allow overwriting an existing "
            "result file."
        ),
    )

    parser.add_argument(
        "--run-id",
        default=None,
        help=(
            "Custom run ID."
        ),
    )

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    args = parse_args()

    print("=" * 80)
    print("MATH-500 SLM EVALUATOR")
    print("=" * 80)

    print(
        f"Model:        {args.model}"
    )

    print(
        f"Ollama URL:   {args.ollama_url}"
    )

    print(
        f"Max tokens:   {args.max_tokens}"
    )

    print(
        f"Temperature:  {args.temperature}"
    )

    print(
        "think=false:  YES"
    )

    print(
        "Steps:        REQUIRED"
    )

    print(
        "Full solution: SAVED + DISPLAYED"
    )

    print()

    # =========================================================================
    # MANDATORY SELF-TEST
    # =========================================================================

    if not run_self_test():
        sys.exit(1)

    # =========================================================================
    # DATASET
    # =========================================================================

    print()
    print("=" * 80)
    print("LOADING DATASET")
    print("=" * 80)

    dataset_path = Path(
        args.dataset
    ).expanduser()

    print(
        f"Dataset: "
        f"{dataset_path.resolve()}"
    )

    try:

        data = load_dataset(
            dataset_path
        )

    except Exception as exc:

        print()
        print(
            f"DATASET ERROR: {exc}"
        )

        sys.exit(1)

    print()

    try:

        validate_dataset(
            data
        )

    except Exception as exc:

        print()
        print(
            f"DATASET ERROR: {exc}"
        )

        sys.exit(1)

    # =========================================================================
    # OUTPUT
    # =========================================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.run_id:

        filename = (
            f"{args.run_id}.json"
        )

    else:

        safe_model = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            args.model,
        )

        filename = (
            f"math500_{safe_model}.json"
        )

    output_path = (
        RESULTS_DIR / filename
    )

    if (
        output_path.exists()
        and not args.fresh
    ):

        print()
        print(
            "ERROR: Result file already exists:"
        )

        print(
            f"  {output_path}"
        )

        print()

        print(
            "Use --fresh with a new "
            "--run-id."
        )

        sys.exit(1)

    # =========================================================================
    # EVALUATE
    # =========================================================================

    try:

        evaluate(
            data=data,
            model=args.model,
            ollama_url=args.ollama_url,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            limit=args.limit,
            output_path=output_path,
            dataset_path=dataset_path,
        )

    except KeyboardInterrupt:

        print()
        print()
        print(
            "Evaluation interrupted by user."
        )

        print(
            "Partial results are available at:"
        )

        print(
            f"  {output_path}"
        )

        sys.exit(130)

    except Exception as exc:

        print()
        print(
            f"EVALUATION ERROR: {exc}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()