#!/usr/bin/env python3
"""
MATH-500 evaluator for Phi-3 via Ollama.

Evaluates all 500 MATH-500 questions.

Features
--------
- Phi-3 through Ollama HTTP API
- Explicit numbered mathematical solution steps
- Final Answer extraction
- Mathematical-equivalence checking
- Strict answer checking
- 20 mandatory mathematical-comparison self-tests
- 10 mandatory answer-extraction self-tests
- Complete model solution printed for every question
- JSON results
- SQLite results
- Resume support
- Per-category accuracy
- Progress reporting
- Reference answers NEVER sent to Ollama
- Handles common LaTeX answer formats

Default model
-------------
phi3:latest

Default dataset
---------------
reports/math500_questions.json

Default outputs
---------------
results/math500_phi3_full_500_steps.json
results/math500_phi3_full_500_steps.db
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional, Any

import requests


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_MODEL = "phi3:latest"

DEFAULT_DATASET = Path(
    "input/datasets/MATH-500/math500_questions.json"
)

DEFAULT_OUTPUT = Path(
    "results/math500_phi3_full_500_steps.json"
)

DEFAULT_DATABASE = Path(
    "results/math500_phi3_full_500_steps.db"
)

OLLAMA_BASE_URL = "http://localhost:11434"

OLLAMA_GENERATE_URL = (
    f"{OLLAMA_BASE_URL}/api/generate"
)

OLLAMA_TAGS_URL = (
    f"{OLLAMA_BASE_URL}/api/tags"
)

# Keep these identical to the Gemma 3 evaluation.
TEMPERATURE = 0

NUM_PREDICT = 2500

MAX_REASONING_STEPS = 12

REQUEST_TIMEOUT_SECONDS = 600

EXPECTED_QUESTION_COUNT = 500

NUMERIC_TOLERANCE = 1e-9


# ============================================================================
# PRINTING
# ============================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


# ============================================================================
# UNICODE NORMALIZATION
# ============================================================================

def normalize_unicode(text: str) -> str:
    replacements = {
        "\u2212": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00d7": "*",
        "\u00f7": "/",
        "\u2215": "/",
        "\u221a": "sqrt",
        "\u03c0": "pi",
        "\u03b8": "theta",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
        "\u2248": "=",
        "\u00b0": " degrees",
        "\u00a0": " ",
        "\u200b": "",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


# ============================================================================
# LATEX HELPERS
# ============================================================================

def strip_latex_wrappers(text: str) -> str:
    """
    Remove outer math-mode delimiters repeatedly.

    Handles:
        \\( ... \\)
        \\[ ... \\]
        $ ... $
        $$ ... $$
    """

    text = text.strip()

    patterns = [
        r"^\$\$(.*?)\$\$$",
        r"^\$(.*?)\$$",
        r"^\\\[(.*?)\\\]$",
        r"^\\\((.*?)\\\)$",
    ]

    while True:
        changed = False

        for pattern in patterns:
            match = re.fullmatch(
                pattern,
                text,
                flags=re.DOTALL,
            )

            if match:
                text = match.group(1).strip()
                changed = True
                break

        if not changed:
            return text


def extract_balanced(
    text: str,
    open_index: int,
):
    """
    Return:

        (contents, closing_index)

    for a {...} group beginning at open_index.
    """

    if (
        open_index >= len(text)
        or text[open_index] != "{"
    ):
        return None, None

    depth = 0

    for i in range(
        open_index,
        len(text),
    ):
        ch = text[i]

        if ch == "{":
            depth += 1

        elif ch == "}":
            depth -= 1

            if depth == 0:
                return (
                    text[
                        open_index + 1:i
                    ],
                    i,
                )

    return None, None


def remove_boxed(text: str) -> str:
    """
    Remove balanced LaTeX \\boxed{...} recursively.
    """

    text = text.strip()

    while r"\boxed{" in text:

        start = text.find(
            r"\boxed{"
        )

        open_index = (
            start
            + len(r"\boxed")
        )

        inner, end = extract_balanced(
            text,
            open_index,
        )

        if inner is None:
            break

        text = (
            text[:start]
            + inner
            + text[end + 1:]
        )

    return text.strip()


def clean_answer(text: str) -> str:
    if text is None:
        return ""

    text = normalize_unicode(
        str(text)
    )

    text = strip_latex_wrappers(
        text
    )

    text = remove_boxed(
        text
    )

    text = text.replace(
        r"\left",
        ""
    )

    text = text.replace(
        r"\right",
        ""
    )

    text = remove_boxed(
        text
    )

    text = strip_latex_wrappers(
        text
    )

    text = text.strip()

    if (
        text.endswith(".")
        and not re.search(
            r"\d\.$",
            text,
        )
    ):
        text = text[:-1].strip()

    return re.sub(
        r"\s+",
        " ",
        text,
    )


# ============================================================================
# LATEX -> PLAIN
# ============================================================================

def latex_to_plain(text: str) -> str:
    """
    Conservative LaTeX conversion.

    Handles:
    - fractions
    - sqrt
    - pi
    - theta
    - powers
    - common operators
    - text/mathrm/operatorname
    """

    text = normalize_unicode(
        str(text)
    )

    text = strip_latex_wrappers(
        text
    )

    text = remove_boxed(
        text
    )

    text = text.replace(
        r"\left",
        ""
    )

    text = text.replace(
        r"\right",
        ""
    )

    text = text.replace(
        r"\cdot",
        "*"
    )

    text = text.replace(
        r"\times",
        "*"
    )

    text = text.replace(
        r"\div",
        "/"
    )

    text = text.replace(
        r"\pi",
        "pi"
    )

    text = text.replace(
        r"\theta",
        "theta"
    )

    text = text.replace(
        r"\infty",
        "inf"
    )

    text = text.replace(
        r"\circ",
        " degrees"
    )

    text = text.replace(
        r"\,",
        ""
    )

    text = text.replace(
        r"\!",
        ""
    )

    text = text.replace(
        r"\;",
        " "
    )

    text = text.replace(
        r"\:",
        " "
    )

    text = text.replace(
        r"\ ",
        " "
    )

    # ------------------------------------------------------------------------
    # Recursive \frac
    # ------------------------------------------------------------------------

    while r"\frac{" in text:

        start = text.find(
            r"\frac{"
        )

        numerator_start = (
            start
            + len(r"\frac")
        )

        numerator, numerator_end = (
            extract_balanced(
                text,
                numerator_start,
            )
        )

        if numerator is None:
            break

        denominator_start = (
            numerator_end + 1
        )

        if (
            denominator_start >= len(text)
            or text[denominator_start] != "{"
        ):
            break

        denominator, denominator_end = (
            extract_balanced(
                text,
                denominator_start,
            )
        )

        if denominator is None:
            break

        replacement = (
            f"({numerator})/({denominator})"
        )

        text = (
            text[:start]
            + replacement
            + text[
                denominator_end + 1:
            ]
        )

    # ------------------------------------------------------------------------
    # sqrt
    # ------------------------------------------------------------------------

    text = re.sub(
        r"\\sqrt\s*\{([^{}]*)\}",
        r"sqrt(\1)",
        text,
    )

    # ------------------------------------------------------------------------
    # text
    # ------------------------------------------------------------------------

    text = re.sub(
        r"\\text\s*\{([^{}]*)\}",
        r"\1",
        text,
    )

    text = re.sub(
        r"\\mathrm\s*\{([^{}]*)\}",
        r"\1",
        text,
    )

    text = re.sub(
        r"\\operatorname\s*\{([^{}]*)\}",
        r"\1",
        text,
    )

    # ------------------------------------------------------------------------
    # Superscripts/subscripts
    # ------------------------------------------------------------------------

    text = re.sub(
        r"\^\{([^{}]+)\}",
        r"^\1",
        text,
    )

    text = re.sub(
        r"_\{([^{}]+)\}",
        r"_\1",
        text,
    )

    text = re.sub(
        r"\\[,;:!]",
        "",
        text,
    )

    text = text.replace(
        r"\%",
        "%"
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


# ============================================================================
# NORMALIZATION
# ============================================================================

def normalize_for_comparison(
    text: str,
) -> str:

    text = normalize_unicode(
        str(text)
    )

    text = strip_latex_wrappers(
        text
    )

    text = remove_boxed(
        text
    )

    text = text.replace(
        r"\left",
        ""
    )

    text = text.replace(
        r"\right",
        ""
    )

    text = latex_to_plain(
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    text = re.sub(
        r"\s*([,;:/=+\-*/%])\s*",
        r"\1",
        text,
    )

    return text.strip().lower()


# ============================================================================
# STRUCTURED PARSING
# ============================================================================

def split_top_level(
    text: str,
    delimiter: str = ",",
):
    parts = []

    start = 0

    stack = []

    pairs = {
        "(": ")",
        "[": "]",
        "{": "}",
    }

    for i, ch in enumerate(text):

        if ch in pairs:
            stack.append(
                pairs[ch]
            )

        elif ch in ")]}":

            if (
                stack
                and ch == stack[-1]
            ):
                stack.pop()

        elif (
            ch == delimiter
            and not stack
        ):
            parts.append(
                text[
                    start:i
                ].strip()
            )

            start = i + 1

    parts.append(
        text[start:].strip()
    )

    return parts


def parse_number(
    text: str,
) -> Optional[float]:

    text = text.strip()

    if not re.fullmatch(
        r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))"
        r"(?:[eE][+-]?\d+)?",
        text,
    ):
        return None

    try:
        return float(text)

    except ValueError:
        return None


def parse_numeric_expression(
    text: str,
) -> Optional[float]:

    text = latex_to_plain(
        text
    ).strip()

    if not text:
        return None

    text = re.sub(
        r"\s*(?:degrees?|deg)\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    direct = parse_number(
        text
    )

    if direct is not None:
        return direct

    expression = text.replace(
        "^",
        "**",
    )

    allowed = {
        "pi": math.pi,
        "e": math.e,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "log": math.log,
        "ln": math.log,
        "exp": math.exp,
        "abs": abs,
    }

    try:
        tree = ast.parse(
            expression,
            mode="eval",
        )

    except SyntaxError:
        return None

    def ev(node):

        if isinstance(
            node,
            ast.Expression,
        ):
            return ev(node.body)

        if isinstance(
            node,
            ast.Constant,
        ):
            if isinstance(
                node.value,
                (int, float),
            ):
                return float(
                    node.value
                )

            return None

        if isinstance(
            node,
            ast.Name,
        ):
            return allowed.get(
                node.id
            )

        if isinstance(
            node,
            ast.UnaryOp,
        ):
            value = ev(
                node.operand
            )

            if value is None:
                return None

            if isinstance(
                node.op,
                ast.USub,
            ):
                return -value

            if isinstance(
                node.op,
                ast.UAdd,
            ):
                return value

            return None

        if isinstance(
            node,
            ast.BinOp,
        ):
            left = ev(
                node.left
            )

            right = ev(
                node.right
            )

            if (
                left is None
                or right is None
            ):
                return None

            try:

                if isinstance(
                    node.op,
                    ast.Add,
                ):
                    return left + right

                if isinstance(
                    node.op,
                    ast.Sub,
                ):
                    return left - right

                if isinstance(
                    node.op,
                    ast.Mult,
                ):
                    return left * right

                if isinstance(
                    node.op,
                    ast.Div,
                ):
                    if right == 0:
                        return None

                    return left / right

                if isinstance(
                    node.op,
                    ast.Pow,
                ):
                    return left ** right

            except (
                ValueError,
                OverflowError,
                ZeroDivisionError,
            ):
                return None

            return None

        if isinstance(
            node,
            ast.Call,
        ):

            if not isinstance(
                node.func,
                ast.Name,
            ):
                return None

            fn = allowed.get(
                node.func.id
            )

            if fn is None:
                return None

            args = []

            for arg in node.args:

                value = ev(arg)

                if value is None:
                    return None

                args.append(
                    value
                )

            try:
                return float(
                    fn(*args)
                )

            except (
                ValueError,
                OverflowError,
                ZeroDivisionError,
            ):
                return None

        return None

    return ev(tree)


# ============================================================================
# NUMERIC + UNIT PARSING
# ============================================================================

def parse_numeric_with_unit(text: str):

    normalized = latex_to_plain(
        str(text)
    ).strip()

    degree_match = re.fullmatch(
        r"(.+?)\s*(?:degrees?|deg)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )

    if degree_match:

        value = parse_numeric_expression(
            degree_match.group(1)
        )

        if value is not None:
            return value, "degrees"

    unit_match = re.fullmatch(
        r"(.+?)\s+"
        r"(inches?|inch|cm|mm|m|km|ft|feet|"
        r"seconds?|minutes?|hours?|days?|"
        r"meters?|degrees?)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )

    if unit_match:

        value = parse_numeric_expression(
            unit_match.group(1)
        )

        if value is not None:
            return (
                value,
                unit_match.group(2).lower(),
            )

    value = parse_numeric_expression(
        normalized
    )

    if value is not None:
        return value, None

    return None, None


# ============================================================================
# STRUCTURED ANSWERS
# ============================================================================

def parse_structured(text: str):

    text = normalize_unicode(
        str(text)
    ).strip()

    text = strip_latex_wrappers(
        text
    )

    text = remove_boxed(
        text
    )

    text = text.replace(
        r"\left",
        ""
    )

    text = text.replace(
        r"\right",
        ""
    )

    text = text.strip()

    if len(text) < 2:
        return None

    opening = text[0]

    closing = text[-1]

    if (
        opening,
        closing,
    ) not in {
        ("(", ")"),
        ("[", "]"),
        ("{", "}"),
    }:
        return None

    inner = text[1:-1].strip()

    if not inner:

        if opening == "(":
            return tuple()

        if opening == "[":
            return []

        return set()

    values = []

    for part in split_top_level(
        inner
    ):

        nested = parse_structured(
            part
        )

        if nested is not None:
            values.append(
                nested
            )

            continue

        numeric, unit = (
            parse_numeric_with_unit(
                part
            )
        )

        if numeric is not None:

            values.append(
                (
                    "__NUMBER__",
                    numeric,
                    unit,
                )
            )

            continue

        values.append(
            normalize_for_comparison(
                part
            )
        )

    if opening == "(":
        return tuple(values)

    if opening == "[":
        return list(values)

    return set(
        freeze(v)
        for v in values
    )


def freeze(value):

    if isinstance(
        value,
        list,
    ):
        return tuple(
            freeze(v)
            for v in value
        )

    if isinstance(
        value,
        tuple,
    ):
        return tuple(
            freeze(v)
            for v in value
        )

    if isinstance(
        value,
        set,
    ):
        return frozenset(
            freeze(v)
            for v in value
        )

    return value


def numbers_equal(
    a: float,
    b: float,
) -> bool:

    return math.isclose(
        a,
        b,
        rel_tol=NUMERIC_TOLERANCE,
        abs_tol=NUMERIC_TOLERANCE,
    )


def numeric_tokens_equal(
    a,
    b,
) -> bool:

    if not (
        isinstance(a, tuple)
        and isinstance(b, tuple)
        and len(a) == 3
        and len(b) == 3
        and a[0] == "__NUMBER__"
        and b[0] == "__NUMBER__"
    ):
        return False

    avalue, aunit = (
        a[1],
        a[2],
    )

    bvalue, bunit = (
        b[1],
        b[2],
    )

    if (
        aunit == "degrees"
        and bunit is None
    ):
        avalue = math.radians(
            avalue
        )

    elif (
        bunit == "degrees"
        and aunit is None
    ):
        bvalue = math.radians(
            bvalue
        )

    return numbers_equal(
        avalue,
        bvalue,
    )


def structured_equal(
    a,
    b,
    unordered=False,
) -> bool:

    if (
        isinstance(a, tuple)
        and len(a) == 3
        and a[0] == "__NUMBER__"
        and isinstance(b, tuple)
        and len(b) == 3
        and b[0] == "__NUMBER__"
    ):
        return numeric_tokens_equal(
            a,
            b,
        )

    if (
        isinstance(a, (int, float))
        and isinstance(
            b,
            (int, float),
        )
    ):
        return numbers_equal(
            float(a),
            float(b),
        )

    if (
        isinstance(a, tuple)
        and isinstance(b, tuple)
    ):

        if len(a) != len(b):
            return False

        if unordered:
            return unordered_equal(
                list(a),
                list(b),
            )

        return all(
            structured_equal(
                x,
                y,
            )
            for x, y in zip(
                a,
                b,
            )
        )

    if (
        isinstance(a, list)
        and isinstance(b, list)
    ):

        if len(a) != len(b):
            return False

        if unordered:
            return unordered_equal(
                a,
                b,
            )

        return all(
            structured_equal(
                x,
                y,
            )
            for x, y in zip(
                a,
                b,
            )
        )

    if (
        isinstance(a, set)
        and isinstance(b, set)
    ):
        return unordered_equal(
            list(a),
            list(b),
        )

    return (
        normalize_for_comparison(
            str(a)
        )
        ==
        normalize_for_comparison(
            str(b)
        )
    )


def unordered_equal(
    a,
    b,
) -> bool:

    if len(a) != len(b):
        return False

    used = [False] * len(b)

    for x in a:

        found = False

        for i, y in enumerate(b):

            if used[i]:
                continue

            if structured_equal(
                x,
                y,
            ):

                used[i] = True

                found = True

                break

        if not found:
            return False

    return True


# ============================================================================
# MAIN MATHEMATICAL EQUIVALENCE
# ============================================================================

def mathematical_equivalent(
    model_answer: str,
    reference_answer: str,
) -> bool:

    if (
        not model_answer
        or not reference_answer
    ):
        return False

    model_clean = clean_answer(
        model_answer
    )

    ref_clean = clean_answer(
        reference_answer
    )

    # Fast canonical comparison.
    if (
        normalize_for_comparison(
            model_clean
        )
        ==
        normalize_for_comparison(
            ref_clean
        )
    ):
        return True

    # Structured comparison.
    model_struct = parse_structured(
        model_clean
    )

    ref_struct = parse_structured(
        ref_clean
    )

    if (
        model_struct is not None
        and ref_struct is not None
    ):

        unordered = (
            isinstance(
                model_struct,
                set,
            )
            or
            isinstance(
                ref_struct,
                set,
            )
        )

        if structured_equal(
            model_struct,
            ref_struct,
            unordered=unordered,
        ):
            return True

    # Scalar numerical comparison.
    model_num, model_unit = (
        parse_numeric_with_unit(
            model_clean
        )
    )

    ref_num, ref_unit = (
        parse_numeric_with_unit(
            ref_clean
        )
    )

    if (
        model_num is not None
        and ref_num is not None
    ):

        if (
            model_unit == "degrees"
            and ref_unit is None
        ):
            model_num = math.radians(
                model_num
            )

        elif (
            ref_unit == "degrees"
            and model_unit is None
        ):
            ref_num = math.radians(
                ref_num
            )

        return numbers_equal(
            model_num,
            ref_num,
        )

    return False


def strict_equal(
    model_answer: str,
    reference_answer: str,
) -> bool:

    return (
        normalize_for_comparison(
            model_answer
        )
        ==
        normalize_for_comparison(
            reference_answer
        )
    )


# ============================================================================
# FINAL ANSWER EXTRACTION
# ============================================================================

def extract_final_answer(
    text: str,
):

    if not text:
        return (
            "",
            "empty_response",
        )

    # Preferred line-based format.
    matches = list(
        re.finditer(
            r"(?im)^\s*Final\s+Answer\s*:\s*(.*?)\s*$",
            text,
        )
    )

    if matches:

        answer = (
            matches[-1]
            .group(1)
            .strip()
        )

        return (
            answer,
            "final_answer_label",
        )

    # Inline fallback.
    matches = list(
        re.finditer(
            r"(?i)Final\s+Answer\s*:\s*(.*?)(?:\n|$)",
            text,
        )
    )

    if matches:

        return (
            matches[-1]
            .group(1)
            .strip(),
            "inline_final_answer_label",
        )

    # Last numbered step.
    numbered = list(
        re.finditer(
            r"(?im)^\s*(?:Step\s+)?\d+[\.\):\-]\s*(.*?)\s*$",
            text,
        )
    )

    if numbered:

        return (
            numbered[-1]
            .group(1)
            .strip(),
            "last_numbered_step",
        )

    return (
        "",
        "no_final_answer",
    )


# ============================================================================
# SELF TESTS
# ============================================================================

def run_comparison_self_test() -> bool:

    tests = [
        ("42", "42", True),
        ("42.0", "42", True),
        (r"\frac{1}{2}", "0.5", True),
        ("1/2", r"\frac{2}{4}", True),
        ("-3/4", "-0.75", True),
        ("(3, 4)", "(3, 4)", True),
        ("[3,4]", "(3,4)", False),
        ("{1,2,3}", "{3,2,1}", True),
        ("0.3333333333333333", "1/3", True),
        (r"\boxed{7}", "7", True),
        (r"$\frac{3}{4}$", "0.75", True),
        (r"(3, \frac{\pi}{2})", "(3, pi/2)", True),
        ("5", "6", False),
        ("1/2", "2/3", False),
        ("(1,2)", "(2,1)", False),
        ("[1,2,3]", "[1,2,3]", True),
        ("sqrt(9)", "3", True),
        ("2^3", "8", True),
        ("1 + 2", "3", True),
        (
            r"\(\left(3, \frac{\pi}{2}\right)\)",
            r"\left( 3, \frac{\pi}{2} \right)",
            True,
        ),
    ]

    passed = 0

    for (
        model,
        ref,
        expected,
    ) in tests:

        got = mathematical_equivalent(
            model,
            ref,
        )

        if got == expected:
            passed += 1

        else:

            print(
                "Comparison self-test FAILED:"
            )

            print(
                "  Model:",
                repr(model),
            )

            print(
                "  Reference:",
                repr(ref),
            )

            print(
                "  Expected:",
                expected,
            )

            print(
                "  Got:",
                got,
            )

    print(
        f"Comparison self-test: "
        f"{passed}/{len(tests)}"
    )

    return passed == len(tests)


def run_extraction_self_test() -> bool:

    tests = [
        (
            "Step 1: Calculate.\n"
            "Final Answer: 42",
            "42",
            "final_answer_label",
        ),
        (
            "Step 1: Work.\n"
            "Step 2: Result.\n"
            "Final Answer: 7",
            "7",
            "final_answer_label",
        ),
        (
            "The result is:\n"
            "Final Answer: \\frac{1}{2}",
            "\\frac{1}{2}",
            "final_answer_label",
        ),
        (
            "Final Answer: (3, 4)",
            "(3, 4)",
            "final_answer_label",
        ),
        (
            "Step 1: x=2\n"
            "Step 2: x=3",
            "x=3",
            "last_numbered_step",
        ),
        (
            "Final Answer: 10\n"
            "Final Answer: 20",
            "20",
            "final_answer_label",
        ),
        (
            "Final Answer: \\boxed{9}",
            "\\boxed{9}",
            "final_answer_label",
        ),
        (
            "",
            "",
            "empty_response",
        ),
        (
            "No answer provided.",
            "",
            "no_final_answer",
        ),
        (
            "The answer is "
            "Final Answer: 15",
            "15",
            "inline_final_answer_label",
        ),
    ]

    passed = 0

    for (
        text,
        expected_answer,
        expected_method,
    ) in tests:

        answer, method = (
            extract_final_answer(
                text
            )
        )

        if (
            answer == expected_answer
            and method == expected_method
        ):
            passed += 1

        else:

            print(
                "Extraction self-test FAILED:"
            )

            print(
                "  Text:",
                repr(text),
            )

            print(
                "  Expected answer:",
                repr(
                    expected_answer
                ),
            )

            print(
                "  Expected method:",
                repr(
                    expected_method
                ),
            )

            print(
                "  Got answer:",
                repr(answer),
            )

            print(
                "  Got method:",
                repr(method),
            )

    print(
        f"Extraction self-test: "
        f"{passed}/{len(tests)}"
    )

    return passed == len(tests)


def run_all_self_tests() -> bool:

    print_header(
        "MANDATORY SELF-TESTS"
    )

    comparison_ok = (
        run_comparison_self_test()
    )

    extraction_ok = (
        run_extraction_self_test()
    )

    print()

    if (
        comparison_ok
        and extraction_ok
    ):

        print(
            "✓ ALL SELF-TESTS PASSED"
        )

        print(
            "✓ SAFE TO START "
            "MATH-500 EVALUATION"
        )

        return True

    print(
        "✗ SELF-TEST FAILURE"
    )

    print(
        "✗ EVALUATION ABORTED"
    )

    return False


# ============================================================================
# DATASET
# ============================================================================

def load_dataset(
    path: Path,
):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Dataset must contain "
            "a JSON list."
        )

    if len(data) != EXPECTED_QUESTION_COUNT:

        raise ValueError(
            f"Expected exactly "
            f"{EXPECTED_QUESTION_COUNT} "
            f"questions, found "
            f"{len(data)}."
        )

    required = [
        "benchmark_index",
        "problem",
        "solution",
        "answer",
        "subject",
        "level",
        "unique_id",
    ]

    for i, question in enumerate(
        data,
        1,
    ):

        missing = [
            field
            for field in required
            if field not in question
        ]

        if missing:

            raise ValueError(
                f"Question {i} "
                f"missing fields: "
                f"{missing}"
            )

    return data


# ============================================================================
# OLLAMA
# ============================================================================

def check_ollama_available(
    model: str,
) -> None:

    try:

        response = requests.get(
            OLLAMA_TAGS_URL,
            timeout=15,
        )

        response.raise_for_status()

        payload = response.json()

    except requests.RequestException as exc:

        raise RuntimeError(
            "Cannot connect to Ollama at "
            f"{OLLAMA_BASE_URL}.\n"
            "Make sure Ollama is running."
        ) from exc

    names = [
        m.get(
            "name",
            "",
        )
        for m in payload.get(
            "models",
            [],
        )
    ]

    if model not in names:

        raise RuntimeError(
            f"Required Ollama model "
            f"'{model}' is not installed.\n\n"
            "Installed models:\n"
            + "\n".join(
                f"  {name}"
                for name in names
            )
            + "\n\n"
            "Install the required model with:\n"
            f"  ollama pull {model}"
        )


# ============================================================================
# CORRUPTION DETECTION
# ============================================================================

def is_obviously_corrupted(
    text: str,
):

    if (
        not text
        or not text.strip()
    ):
        return True, "empty_response"

    t = text.strip()

    low = t.lower()

    markers = [
        "nan nan nan",
        "null null null",
        "undefined undefined",
        "!!!!!!!!!!!!!!!!",
        "????????????????",
    ]

    for marker in markers:

        if marker in low:

            return (
                True,
                f"corruption_marker:{marker}",
            )

    if re.search(
        r"(.)\1{30,}",
        t,
    ):

        return (
            True,
            "excessive_character_repetition",
        )

    tokens = re.findall(
        r"\S+",
        t,
    )

    if len(tokens) >= 20:

        counts = defaultdict(int)

        for tok in tokens:

            counts[
                tok.lower()
            ] += 1

        if (
            max(
                counts.values()
            )
            / len(tokens)
            > 0.70
        ):

            return (
                True,
                "excessive_token_repetition",
            )

    return False, ""


# ============================================================================
# PHI-3 PROMPT
# ============================================================================

def build_prompt(
    problem: str,
) -> str:

    return f"""Solve the following mathematical problem.

You must show your mathematical work using explicit numbered steps.

Requirements:
1. Solve the problem yourself.
2. Show the important mathematical calculations.
3. Use clear and concise reasoning.
4. Use at most {MAX_REASONING_STEPS} numbered steps.
5. Do not skip the essential calculation leading to the answer.
6. Check the result before giving the final answer.
7. Do not use the benchmark/reference answer.
8. End with exactly one line in this format:

Final Answer: <answer>

The Final Answer line must contain ONLY the final answer.
Do not put an explanation after the Final Answer line.

Problem:
{problem}
"""


# ============================================================================
# OLLAMA GENERATION
# ============================================================================

def call_ollama(
    model: str,
    prompt: str,
):

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": NUM_PREDICT,
        },
    }

    start = time.time()

    try:

        response = requests.post(
            OLLAMA_GENERATE_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

        response.raise_for_status()

        data = response.json()

    except requests.Timeout:

        return "", {
            "error": "timeout",
            "elapsed_seconds":
                time.time() - start,
        }

    except requests.RequestException as exc:

        return "", {
            "error": repr(exc),
            "elapsed_seconds":
                time.time() - start,
        }

    except ValueError as exc:

        return "", {
            "error":
                f"invalid Ollama JSON: {exc}",
            "elapsed_seconds":
                time.time() - start,
        }

    elapsed = (
        time.time() - start
    )

    text = str(
        data.get(
            "response",
            "",
        )
        or ""
    ).strip()

    return text, {
        "elapsed_seconds": elapsed,
        "done": data.get(
            "done"
        ),
        "done_reason": data.get(
            "done_reason"
        ),
        "eval_count": data.get(
            "eval_count"
        ),
        "prompt_eval_count": data.get(
            "prompt_eval_count"
        ),
        "think": False,
        "temperature": TEMPERATURE,
        "num_predict": NUM_PREDICT,
    }


# ============================================================================
# SQLITE
# ============================================================================

def create_database(
    conn: sqlite3.Connection,
) -> None:

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_number INTEGER NOT NULL,
            benchmark_index INTEGER NOT NULL,
            unique_id TEXT,
            subject TEXT,
            level TEXT,
            problem TEXT,
            reference_answer TEXT,
            model_answer TEXT,
            model_solution TEXT,
            extraction_method TEXT,
            mathematical_correct INTEGER,
            strict_correct INTEGER,
            elapsed_seconds REAL,
            error TEXT,
            raw_json TEXT
        )
        """
    )

    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS
        idx_results_benchmark_index
        ON results(benchmark_index)
        """
    )

    conn.commit()


def insert_metadata(
    conn: sqlite3.Connection,
    metadata: dict[str, Any],
) -> None:

    for key, value in metadata.items():

        conn.execute(
            """
            INSERT OR REPLACE INTO metadata(
                key,
                value
            )
            VALUES (?, ?)
            """,
            (
                key,
                json.dumps(
                    value,
                    ensure_ascii=False,
                ),
            ),
        )

    conn.commit()


def get_completed_indices(
    conn: sqlite3.Connection,
):

    rows = conn.execute(
        """
        SELECT benchmark_index
        FROM results
        """
    ).fetchall()

    return {
        int(row[0])
        for row in rows
    }


def insert_result(
    conn: sqlite3.Connection,
    result: dict[str, Any],
) -> None:

    conn.execute(
        """
        INSERT OR REPLACE INTO results (
            question_number,
            benchmark_index,
            unique_id,
            subject,
            level,
            problem,
            reference_answer,
            model_answer,
            model_solution,
            extraction_method,
            mathematical_correct,
            strict_correct,
            elapsed_seconds,
            error,
            raw_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result[
                "question_number"
            ],

            result[
                "benchmark_index"
            ],

            result[
                "unique_id"
            ],

            result[
                "subject"
            ],

            str(
                result["level"]
            ),

            result[
                "problem"
            ],

            result[
                "reference_answer"
            ],

            result[
                "model_answer"
            ],

            result[
                "model_solution"
            ],

            result[
                "extraction_method"
            ],

            int(
                result[
                    "mathematical_correct"
                ]
            ),

            int(
                result[
                    "strict_correct"
                ]
            ),

            result[
                "elapsed_seconds"
            ],

            result.get(
                "error",
                "",
            ),

            json.dumps(
                result,
                ensure_ascii=False,
            ),
        ),
    )

    conn.commit()


# ============================================================================
# LOAD EXISTING RESULTS
# ============================================================================

def load_existing_results(
    conn: sqlite3.Connection,
):

    rows = conn.execute(
        """
        SELECT raw_json
        FROM results
        ORDER BY question_number
        """
    ).fetchall()

    results = []

    for row in rows:

        try:

            result = json.loads(
                row[0]
            )

            results.append(
                result
            )

        except (
            json.JSONDecodeError,
            TypeError,
        ):

            continue

    return results


# ============================================================================
# JSON OUTPUT
# ============================================================================

def write_json_output(
    output_path: Path,
    model: str,
    dataset_path: Path,
    results,
) -> None:

    results = sorted(
        results,
        key=lambda x: x[
            "question_number"
        ],
    )

    correct_math = sum(
        bool(
            r["mathematical_correct"]
        )
        for r in results
    )

    correct_strict = sum(
        bool(
            r["strict_correct"]
        )
        for r in results
    )

    category_stats = defaultdict(
        lambda: {
            "total": 0,
            "math_correct": 0,
            "strict_correct": 0,
        }
    )

    for result in results:

        subject = result[
            "subject"
        ]

        category_stats[
            subject
        ]["total"] += 1

        category_stats[
            subject
        ]["math_correct"] += int(
            result[
                "mathematical_correct"
            ]
        )

        category_stats[
            subject
        ]["strict_correct"] += int(
            result[
                "strict_correct"
            ]
        )

    metadata = {
        "model": model,
        "dataset": str(
            dataset_path
        ),
        "question_count": len(
            results
        ),
        "expected_question_count":
            EXPECTED_QUESTION_COUNT,
        "temperature":
            TEMPERATURE,
        "num_predict":
            NUM_PREDICT,
        "think": False,
        "ollama_api":
            OLLAMA_GENERATE_URL,
        "max_reasoning_steps":
            MAX_REASONING_STEPS,
        "reference_answers_sent_to_ollama":
            False,
        "mathematical_correct":
            correct_math,
        "strict_correct":
            correct_strict,
        "mathematical_accuracy":
            (
                correct_math / len(results)
                if results
                else 0.0
            ),
        "strict_accuracy":
            (
                correct_strict / len(results)
                if results
                else 0.0
            ),
        "category_results":
            dict(category_stats),
    }

    payload = {
        "metadata": metadata,
        "results": results,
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
            payload,
            f,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate(
    dataset,
    model: str,
    dataset_path: Path,
    output_path: Path,
    database_path: Path,
    resume: bool = True,
):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        database_path
    )

    create_database(
        conn
    )

    insert_metadata(
        conn,
        {
            "model": model,
            "dataset": str(
                dataset_path
            ),
            "question_count":
                len(dataset),
            "expected_question_count":
                EXPECTED_QUESTION_COUNT,
            "temperature":
                TEMPERATURE,
            "num_predict":
                NUM_PREDICT,
            "think": False,
            "ollama_api":
                OLLAMA_GENERATE_URL,
            "max_reasoning_steps":
                MAX_REASONING_STEPS,
            "reference_answers_sent_to_ollama":
                False,
        },
    )

    existing_results = (
        load_existing_results(
            conn
        )
        if resume
        else []
    )

    completed_indices = (
        get_completed_indices(
            conn
        )
        if resume
        else set()
    )

    if existing_results:

        print(
            f"Resume mode: found "
            f"{len(existing_results)} "
            f"completed questions."
        )

    results_by_index = {
        int(
            result[
                "benchmark_index"
            ]
        ): result
        for result in existing_results
    }

    print_header(
        "PHI-3 MATH-500 EVALUATION"
    )

    print(
        "Reference answers are kept local."
    )

    print(
        "Reference answers are NOT sent "
        "to Phi-3."
    )

    print(
        f"Total questions: "
        f"{len(dataset)}"
    )

    print(
        f"Model: {model}"
    )

    print(
        f"Temperature: "
        f"{TEMPERATURE}"
    )

    print(
        f"Num predict: "
        f"{NUM_PREDICT}"
    )

    print(
        f"Maximum reasoning steps: "
        f"{MAX_REASONING_STEPS}"
    )

    for index, question in enumerate(
        dataset,
        1,
    ):

        benchmark_index = int(
            question[
                "benchmark_index"
            ]
        )

        # ------------------------------------------------------------
        # Resume
        # ------------------------------------------------------------

        if (
            resume
            and benchmark_index
            in completed_indices
        ):

            old_result = (
                results_by_index.get(
                    benchmark_index
                )
            )

            print()
            print(
                f"[{index}/{len(dataset)}] "
                f"Already completed — "
                f"skipping."
            )

            if old_result:

                status = (
                    "✓"
                    if old_result[
                        "mathematical_correct"
                    ]
                    else "✗"
                )

                print(
                    f"  Existing result: "
                    f"{status} "
                    f"{old_result.get('model_answer', '')}"
                )

            continue

        # ------------------------------------------------------------
        # Question header
        # ------------------------------------------------------------

        print()
        print("=" * 100)

        print(
            f"Question "
            f"{index}/{len(dataset)} | "
            f"benchmark_index="
            f"{benchmark_index}"
        )

        print(
            f"Subject: "
            f"{question['subject']} | "
            f"Level: "
            f"{question['level']}"
        )

        print("=" * 100)

        # ------------------------------------------------------------
        # Reference answer
        # ------------------------------------------------------------

        reference_answer = str(
            question["answer"]
        )

        # ------------------------------------------------------------
        # Prompt
        # ------------------------------------------------------------

        prompt = build_prompt(
            question["problem"]
        )

        # ------------------------------------------------------------
        # Phi-3
        # ------------------------------------------------------------

        model_solution, metadata = (
            call_ollama(
                model,
                prompt,
            )
        )

        # ------------------------------------------------------------
        # Corruption check
        # ------------------------------------------------------------

        corrupted, corruption_reason = (
            is_obviously_corrupted(
                model_solution
            )
        )

        if corrupted:

            model_answer = ""

            extraction_method = (
                "corrupted_response"
            )

            math_correct = False

            strict_correct_result = False

            metadata["error"] = (
                corruption_reason
            )

        else:

            model_answer, extraction_method = (
                extract_final_answer(
                    model_solution
                )
            )

            math_correct = (
                mathematical_equivalent(
                    model_answer,
                    reference_answer,
                )
            )

            strict_correct_result = (
                strict_equal(
                    model_answer,
                    reference_answer,
                )
            )

        elapsed = metadata.get(
            "elapsed_seconds",
            0.0,
        )

        error = metadata.get(
            "error",
            "",
        )

        # ------------------------------------------------------------
        # Print complete solution
        # ------------------------------------------------------------

        print()
        print(
            "MODEL SOLUTION / STEPS:"
        )

        print(
            "~" * 100
        )

        if model_solution.strip():

            print(
                model_solution.strip()
            )

        else:

            print(
                "<empty model response>"
            )

        print(
            "~" * 100
        )

        # ------------------------------------------------------------
        # Result
        # ------------------------------------------------------------

        print()

        print(
            "Result:",
            (
                "✓ CORRECT"
                if math_correct
                else "✗ INCORRECT"
            ),
        )

        print(
            f"  Extracted answer : "
            f"{model_answer!r}"
        )

        print(
            f"  Reference answer : "
            f"{reference_answer!r}"
        )

        print(
            f"  Mathematical     : "
            f"{math_correct}"
        )

        print(
            f"  Strict           : "
            f"{strict_correct_result}"
        )

        print(
            f"  Extraction       : "
            f"{extraction_method}"
        )

        print(
            f"  Elapsed          : "
            f"{elapsed:.2f}s"
        )

        if error:

            print(
                f"  ERROR            : "
                f"{error}"
            )

        # ------------------------------------------------------------
        # Store result
        # ------------------------------------------------------------

        result = {
            "question_number":
                index,

            "benchmark_index":
                benchmark_index,

            "unique_id":
                question[
                    "unique_id"
                ],

            "subject":
                question[
                    "subject"
                ],

            "level":
                question[
                    "level"
                ],

            "problem":
                question[
                    "problem"
                ],

            "reference_answer":
                reference_answer,

            "model_answer":
                model_answer,

            "model_solution":
                model_solution,

            "extraction_method":
                extraction_method,

            "mathematical_correct":
                math_correct,

            "strict_correct":
                strict_correct_result,

            "elapsed_seconds":
                elapsed,

            "error":
                error,
        }

        insert_result(
            conn,
            result,
        )

        results_by_index[
            benchmark_index
        ] = result

        completed_indices.add(
            benchmark_index
        )

        # ------------------------------------------------------------
        # Write JSON after EVERY question.
        #
        # This means the JSON is also safe if the program is interrupted.
        # ------------------------------------------------------------

        all_results = list(
            results_by_index.values()
        )

        write_json_output(
            output_path=
                output_path,

            model=model,

            dataset_path=
                dataset_path,

            results=all_results,
        )

        # ------------------------------------------------------------
        # Progress
        # ------------------------------------------------------------

        completed_count = len(
            all_results
        )

        correct_math = sum(
            int(
                r[
                    "mathematical_correct"
                ]
            )
            for r in all_results
        )

        correct_strict = sum(
            int(
                r[
                    "strict_correct"
                ]
            )
            for r in all_results
        )

        print()
        print(
            "PROGRESS:"
        )

        print(
            f"  Completed: "
            f"{completed_count}/"
            f"{len(dataset)}"
        )

        print(
            f"  Mathematical: "
            f"{correct_math}/"
            f"{completed_count} "
            f"("
            f"{correct_math / completed_count * 100:.2f}%"
            f")"
        )

        print(
            f"  Strict: "
            f"{correct_strict}/"
            f"{completed_count} "
            f"("
            f"{correct_strict / completed_count * 100:.2f}%"
            f")"
        )

    # ------------------------------------------------------------------------
    # Close DB
    # ------------------------------------------------------------------------

    conn.close()

    # ------------------------------------------------------------------------
    # Final results
    # ------------------------------------------------------------------------

    final_results = list(
        results_by_index.values()
    )

    final_results.sort(
        key=lambda x:
            x[
                "question_number"
            ]
    )

    write_json_output(
        output_path=
            output_path,

        model=model,

        dataset_path=
            dataset_path,

        results=final_results,
    )

    correct_math = sum(
        int(
            r[
                "mathematical_correct"
            ]
        )
        for r in final_results
    )

    correct_strict = sum(
        int(
            r[
                "strict_correct"
            ]
        )
        for r in final_results
    )

    print_header(
        "FINAL MATH-500 RESULTS"
    )

    print(
        f"Model: "
        f"{model}"
    )

    print(
        f"Questions completed: "
        f"{len(final_results)}/"
        f"{EXPECTED_QUESTION_COUNT}"
    )

    if final_results:

        print(
            f"Mathematical: "
            f"{correct_math}/"
            f"{len(final_results)} "
            f"("
            f"{correct_math / len(final_results) * 100:.2f}%"
            f")"
        )

        print(
            f"Strict: "
            f"{correct_strict}/"
            f"{len(final_results)} "
            f"("
            f"{correct_strict / len(final_results) * 100:.2f}%"
            f")"
        )

    # ------------------------------------------------------------------------
    # Category results
    # ------------------------------------------------------------------------

    category_stats = defaultdict(
        lambda: {
            "total": 0,
            "math_correct": 0,
            "strict_correct": 0,
        }
    )

    for result in final_results:

        subject = result[
            "subject"
        ]

        category_stats[
            subject
        ]["total"] += 1

        category_stats[
            subject
        ]["math_correct"] += int(
            result[
                "mathematical_correct"
            ]
        )

        category_stats[
            subject
        ]["strict_correct"] += int(
            result[
                "strict_correct"
            ]
        )

    print()
    print(
        "CATEGORY RESULTS"
    )

    print(
        "-" * 100
    )

    for subject in sorted(
        category_stats
    ):

        stats = (
            category_stats[
                subject
            ]
        )

        total = stats[
            "total"
        ]

        print(
            f"{subject:25s} "
            f"Math: "
            f"{stats['math_correct']:3d}/"
            f"{total:<3d} "
            f"("
            f"{stats['math_correct'] / total * 100:6.2f}%"
            f") | "
            f"Strict: "
            f"{stats['strict_correct']:3d}/"
            f"{total:<3d} "
            f"("
            f"{stats['strict_correct'] / total * 100:6.2f}%"
            f")"
        )

    print()
    print(
        "OUTPUT FILES"
    )

    print(
        "-" * 100
    )

    print(
        f"JSON:   "
        f"{output_path}"
    )

    print(
        f"SQLite: "
        f"{database_path}"
    )

    if (
        len(final_results)
        == EXPECTED_QUESTION_COUNT
    ):

        print()
        print(
            "✓ ALL 500 QUESTIONS COMPLETED"
        )

    else:

        print()
        print(
            f"⚠ {len(final_results)} "
            f"questions completed."
        )

        print(
            "The run can be continued "
            "with --resume."
        )


# ============================================================================
# ARGUMENTS
# ============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Phi-3 on all "
            "500 MATH-500 questions "
            "using Ollama."
        )
    )

    parser.add_argument(
        "--model",
        choices=["phi3:latest"],
        default=DEFAULT_MODEL,
        help="Phi-3 evaluator is restricted to phi3:latest.",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE,
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run self-tests only.",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Do not resume an existing "
            "SQLite evaluation."
        ),
    )

    return parser.parse_args()


# ============================================================================
# MAIN
# ============================================================================

def main():

    args = parse_args()

    print_header(
        "PHI-3 MATH-500 EVALUATOR"
    )

    print(
        f"Model:               "
        f"{args.model}"
    )

    print(
        f"Dataset:             "
        f"{args.dataset}"
    )

    print(
        f"Questions:           "
        f"{EXPECTED_QUESTION_COUNT}"
    )

    print(
        f"JSON output:         "
        f"{args.output}"
    )

    print(
        f"SQLite database:     "
        f"{args.database}"
    )

    print(
        f"Temperature:         "
        f"{TEMPERATURE}"
    )

    print(
        f"Num predict:         "
        f"{NUM_PREDICT}"
    )

    print(
        f"Max reasoning steps: "
        f"{MAX_REASONING_STEPS}"
    )

    # ------------------------------------------------------------------------
    # Self tests
    # ------------------------------------------------------------------------

    if args.self_test:

        sys.exit(
            0
            if run_all_self_tests()
            else 1
        )

    # ------------------------------------------------------------------------
    # Mandatory self tests
    # ------------------------------------------------------------------------

    if not run_all_self_tests():

        sys.exit(1)

    # ------------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------------

    try:

        dataset = load_dataset(
            args.dataset
        )

        print()
        print(
            f"✓ Loaded "
            f"{len(dataset)} "
            f"questions successfully."
        )

    except Exception as exc:

        print()
        print(
            f"ERROR loading dataset: "
            f"{exc}"
        )

        sys.exit(1)

    # ------------------------------------------------------------------------
    # Ollama
    # ------------------------------------------------------------------------

    try:

        check_ollama_available(
            args.model
        )

        print(
            f"✓ Ollama model "
            f"'{args.model}' "
            f"is available."
        )

    except Exception as exc:

        print()
        print(
            f"ERROR checking Ollama: "
            f"{exc}"
        )

        sys.exit(1)

    # ------------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------------

    try:

        evaluate(
            dataset=dataset,
            model=args.model,
            dataset_path=args.dataset,
            output_path=args.output,
            database_path=args.database,
            resume=not args.no_resume,
        )

    except KeyboardInterrupt:

        print()
        print(
            "Evaluation interrupted "
            "by user."
        )

        print(
            "Completed SQLite/JSON "
            "results have been preserved."
        )

        print(
            "Run the same command again "
            "to resume."
        )

        sys.exit(130)

    except Exception as exc:

        print()
        print(
            "FATAL ERROR:"
        )

        print(
            f"{type(exc).__name__}: "
            f"{exc}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()