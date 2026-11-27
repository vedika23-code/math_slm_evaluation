"""
MATH-500 Dataset Analysis
=========================

Loads HuggingFaceH4/MATH-500 and produces a detailed
dataset analysis report for the SLM mathematical evaluation project.

Outputs:
    reports/math500_analysis.txt
    reports/math500_subject_level.csv
    reports/math500_level_summary.csv
    reports/math500_subject_summary.csv
    reports/math500_questions.json

The script does NOT modify the original Hugging Face dataset.
"""

from collections import Counter, defaultdict
from datasets import load_dataset
import csv
import json
import os


DATASET_NAME = "HuggingFaceH4/MATH-500"
OUTPUT_DIR = "reports"


def load_math500():
    """Load the MATH-500 test split."""
    print("=" * 70)
    print("LOADING MATH-500")
    print("=" * 70)

    dataset = load_dataset(DATASET_NAME, split="test")

    print(f"Dataset: {DATASET_NAME}")
    print(f"Total questions: {len(dataset)}")

    return dataset


def analyze_basic(dataset):
    """Analyze basic dataset properties."""

    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    print(f"Total questions : {len(dataset)}")
    print(f"Columns         : {dataset.column_names}")

    print("\nExpected fields:")
    expected = [
        "problem",
        "solution",
        "answer",
        "subject",
        "level",
        "unique_id",
    ]

    for field in expected:
        if field in dataset.column_names:
            print(f"  ✓ {field}")
        else:
            print(f"  ✗ {field} MISSING")


def analyze_subjects(dataset):
    """Analyze mathematical subjects."""

    counter = Counter(item["subject"] for item in dataset)

    print("\n" + "=" * 70)
    print("SUBJECT DISTRIBUTION")
    print("=" * 70)

    print(f"{'Subject':30} {'Questions':>10} {'Percentage':>12}")
    print("-" * 55)

    for subject, count in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        percentage = (count / len(dataset)) * 100
        print(f"{subject:30} {count:>10} {percentage:>11.1f}%")

    return counter


def analyze_levels(dataset):
    """Analyze difficulty levels."""

    counter = Counter(item["level"] for item in dataset)

    print("\n" + "=" * 70)
    print("DIFFICULTY DISTRIBUTION")
    print("=" * 70)

    print(f"{'Level':15} {'Questions':>10} {'Percentage':>12}")
    print("-" * 40)

    for level in sorted(counter):
        count = counter[level]
        percentage = (count / len(dataset)) * 100
        print(f"Level {level:<9} {count:>10} {percentage:>11.1f}%")

    hard_count = sum(counter.get(level, 0) for level in [4, 5])
    hard_percentage = (hard_count / len(dataset)) * 100

    print("-" * 40)
    print(
        f"Level 4-5     {hard_count:>10} "
        f"{hard_percentage:>11.1f}%"
    )

    return counter


def analyze_subject_level(dataset):
    """Create subject × difficulty distribution."""

    matrix = defaultdict(Counter)

    for item in dataset:
        subject = item["subject"]
        level = item["level"]
        matrix[subject][level] += 1

    subjects = sorted(matrix.keys())
    levels = sorted(
        {level for subject in matrix.values() for level in subject.keys()}
    )

    print("\n" + "=" * 70)
    print("SUBJECT × DIFFICULTY")
    print("=" * 70)

    header = f"{'Subject':30}"
    for level in levels:
        header += f"{'L' + str(level):>8}"
    header += f"{'Total':>10}"

    print(header)
    print("-" * len(header))

    for subject in subjects:
        row = f"{subject:30}"
        total = 0

        for level in levels:
            count = matrix[subject].get(level, 0)
            total += count
            row += f"{count:>8}"

        row += f"{total:>10}"
        print(row)

    return matrix


def analyze_content(dataset):
    """Analyze question/solution content."""

    print("\n" + "=" * 70)
    print("CONTENT QUALITY CHECK")
    print("=" * 70)

    missing_problem = 0
    missing_solution = 0
    missing_answer = 0
    missing_subject = 0
    missing_level = 0
    duplicate_problems = []

    problems = []

    for item in dataset:
        problem = item.get("problem")
        solution = item.get("solution")
        answer = item.get("answer")
        subject = item.get("subject")
        level = item.get("level")

        if not problem:
            missing_problem += 1

        if not solution:
            missing_solution += 1

        if not answer:
            missing_answer += 1

        if not subject:
            missing_subject += 1

        if level is None:
            missing_level += 1

        if problem:
            problems.append(problem)

    counts = Counter(problems)

    for problem, count in counts.items():
        if count > 1:
            duplicate_problems.append((problem, count))

    print(f"Missing problems   : {missing_problem}")
    print(f"Missing solutions  : {missing_solution}")
    print(f"Missing answers    : {missing_answer}")
    print(f"Missing subjects   : {missing_subject}")
    print(f"Missing levels     : {missing_level}")
    print(f"Duplicate problems : {len(duplicate_problems)}")

    if duplicate_problems:
        print("\nDuplicate examples:")
        for problem, count in duplicate_problems[:5]:
            print(f"  ({count} occurrences) {problem[:100]}")

    return {
        "missing_problem": missing_problem,
        "missing_solution": missing_solution,
        "missing_answer": missing_answer,
        "missing_subject": missing_subject,
        "missing_level": missing_level,
        "duplicate_count": len(duplicate_problems),
    }


def analyze_question_lengths(dataset):
    """Analyze approximate question lengths."""

    lengths = []

    for item in dataset:
        problem = item.get("problem", "")
        lengths.append(len(problem))

    average_length = sum(lengths) / len(lengths)
    shortest = min(lengths)
    longest = max(lengths)

    print("\n" + "=" * 70)
    print("QUESTION LENGTH")
    print("=" * 70)

    print(f"Shortest question : {shortest} characters")
    print(f"Longest question  : {longest} characters")
    print(f"Average length    : {average_length:.1f} characters")

    return {
        "shortest": shortest,
        "longest": longest,
        "average": average_length,
    }


def show_examples(dataset):
    """Show representative examples."""

    print("\n" + "=" * 70)
    print("REPRESENTATIVE QUESTIONS")
    print("=" * 70)

    for level in [1, 2, 3, 4, 5]:
        examples = [
            item for item in dataset
            if item["level"] == level
        ]

        if not examples:
            continue

        item = examples[0]

        print(
            f"\n--- Level {level} | "
            f"{item['subject']} ---"
        )
        print(item["problem"])
        print(f"Answer: {item['answer']}")


def save_subject_summary(subject_counts):
    """Save subject summary CSV."""

    path = os.path.join(
        OUTPUT_DIR,
        "math500_subject_summary.csv"
    )

    total = sum(subject_counts.values())

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "subject",
            "questions",
            "percentage"
        ])

        for subject, count in sorted(
            subject_counts.items(),
            key=lambda x: (-x[1], x[0])
        ):
            writer.writerow([
                subject,
                count,
                round((count / total) * 100, 2)
            ])

    return path


def save_level_summary(level_counts):
    """Save difficulty summary CSV."""

    path = os.path.join(
        OUTPUT_DIR,
        "math500_level_summary.csv"
    )

    total = sum(level_counts.values())

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "level",
            "questions",
            "percentage"
        ])

        for level in sorted(level_counts):
            count = level_counts[level]

            writer.writerow([
                level,
                count,
                round((count / total) * 100, 2)
            ])

    return path


def save_subject_level(matrix):
    """Save subject × level CSV."""

    path = os.path.join(
        OUTPUT_DIR,
        "math500_subject_level.csv"
    )

    subjects = sorted(matrix.keys())

    levels = sorted(
        {
            level
            for subject in matrix.values()
            for level in subject.keys()
        }
    )

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow(
            ["subject"] +
            [f"level_{level}" for level in levels] +
            ["total"]
        )

        for subject in subjects:
            values = [
                matrix[subject].get(level, 0)
                for level in levels
            ]

            writer.writerow(
                [subject] +
                values +
                [sum(values)]
            )

    return path


def save_questions(dataset):
    """Save all 500 questions locally as JSON."""

    path = os.path.join(
        OUTPUT_DIR,
        "math500_questions.json"
    )

    questions = []

    for index, item in enumerate(dataset, start=1):
        questions.append({
            "benchmark_index": index,
            "problem": item["problem"],
            "solution": item["solution"],
            "answer": item["answer"],
            "subject": item["subject"],
            "level": item["level"],
            "unique_id": item["unique_id"],
        })

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            questions,
            file,
            indent=2,
            ensure_ascii=False
        )

    return path


def create_text_report(
    dataset,
    subject_counts,
    level_counts,
    matrix,
    quality,
    lengths,
):
    """Create a complete human-readable report."""

    path = os.path.join(
        OUTPUT_DIR,
        "math500_analysis.txt"
    )

    with open(path, "w", encoding="utf-8") as file:

        file.write("=" * 70 + "\n")
        file.write("MATH-500 DATASET ANALYSIS REPORT\n")
        file.write("=" * 70 + "\n\n")

        file.write("Dataset\n")
        file.write("-" * 70 + "\n")
        file.write(f"Source: {DATASET_NAME}\n")
        file.write(f"Total questions: {len(dataset)}\n")
        file.write(
            "Purpose: SLM mathematical reasoning evaluation\n\n"
        )

        file.write("SUBJECT DISTRIBUTION\n")
        file.write("-" * 70 + "\n")

        for subject, count in sorted(
            subject_counts.items(),
            key=lambda x: (-x[1], x[0])
        ):
            percentage = (count / len(dataset)) * 100

            file.write(
                f"{subject}: {count} "
                f"({percentage:.1f}%)\n"
            )

        file.write("\nDIFFICULTY DISTRIBUTION\n")
        file.write("-" * 70 + "\n")

        for level in sorted(level_counts):
            count = level_counts[level]
            percentage = (count / len(dataset)) * 100

            file.write(
                f"Level {level}: {count} "
                f"({percentage:.1f}%)\n"
            )

        hard_count = sum(
            level_counts.get(level, 0)
            for level in [4, 5]
        )

        file.write(
            f"\nLevel 4-5 total: {hard_count} "
            f"({(hard_count / len(dataset)) * 100:.1f}%)\n"
        )

        file.write("\nSUBJECT × DIFFICULTY\n")
        file.write("-" * 70 + "\n")

        levels = sorted(
            {
                level
                for subject in matrix.values()
                for level in subject.keys()
            }
        )

        for subject in sorted(matrix):
            file.write(f"\n{subject}\n")

            for level in levels:
                count = matrix[subject].get(level, 0)

                file.write(
                    f"  Level {level}: {count}\n"
                )

        file.write("\nDATA QUALITY\n")
        file.write("-" * 70 + "\n")

        for key, value in quality.items():
            file.write(
                f"{key}: {value}\n"
            )

        file.write("\nQUESTION LENGTH\n")
        file.write("-" * 70 + "\n")
        file.write(
            f"Shortest: {lengths['shortest']} characters\n"
        )
        file.write(
            f"Longest: {lengths['longest']} characters\n"
        )
        file.write(
            f"Average: {lengths['average']:.1f} characters\n"
        )

        file.write("\nRESEARCH NOTES\n")
        file.write("-" * 70 + "\n")

        file.write(
            "The dataset contains 500 mathematical problems "
            "with subject and difficulty metadata.\n"
        )

        file.write(
            "Difficulty levels range from Level 1 through Level 5.\n"
        )

        file.write(
            "Level 4 and Level 5 problems are treated as the "
            "higher-difficulty portion of the benchmark.\n"
        )

        file.write(
            "The original subject and level labels are preserved.\n"
        )

    return path


def main():
    """Main analysis pipeline."""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dataset = load_math500()

    analyze_basic(dataset)

    subject_counts = analyze_subjects(dataset)

    level_counts = analyze_levels(dataset)

    matrix = analyze_subject_level(dataset)

    quality = analyze_content(dataset)

    lengths = analyze_question_lengths(dataset)

    show_examples(dataset)

    subject_file = save_subject_summary(subject_counts)
    level_file = save_level_summary(level_counts)
    matrix_file = save_subject_level(matrix)
    questions_file = save_questions(dataset)

    report_file = create_text_report(
        dataset,
        subject_counts,
        level_counts,
        matrix,
        quality,
        lengths,
    )

    print("\n" + "=" * 70)
    print("FILES CREATED")
    print("=" * 70)

    print(f"✓ {report_file}")
    print(f"✓ {subject_file}")
    print(f"✓ {level_file}")
    print(f"✓ {matrix_file}")
    print(f"✓ {questions_file}")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
