import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from pathlib import Path

# ============================================================
# SETTINGS
# ============================================================

RESULTS_FOLDER = Path("results")
OUTPUT_FILE = "Model_Evaluation_500Q.xlsx"

# ============================================================
# FIND CSV FILES
# ============================================================

csv_files = sorted(RESULTS_FOLDER.glob("*.csv"))

if not csv_files:
    print("ERROR: No CSV files found in results/")
    print("Make sure your CSV files are inside:")
    print("math_slm_evaluation/results/")
    exit()

print("=" * 60)
print("MODEL EVALUATION → EXCEL WORKBOOK")
print("=" * 60)
print(f"Found {len(csv_files)} CSV files\n")

# ============================================================
# CREATE WORKBOOK
# ============================================================

wb = Workbook()

# Remove default sheet
default_sheet = wb.active
wb.remove(default_sheet)

summary_data = []

# ============================================================
# PROCESS EACH CSV
# ============================================================

for csv_file in csv_files:

    print(f"Processing: {csv_file.name}")

    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"  ERROR reading file: {e}")
        continue

    # --------------------------------------------------------
    # MODEL NAME
    # --------------------------------------------------------

    model_name = csv_file.stem

    # Remove common filename suffix
    model_name = model_name.replace("_ALL_500", "")
    model_name = model_name.replace("_500", "")

    # Excel sheet names cannot exceed 31 characters
    sheet_name = model_name[:31]

    # Make sure sheet name is unique
    original_sheet_name = sheet_name
    counter = 2

    while sheet_name in wb.sheetnames:
        sheet_name = f"{original_sheet_name[:28]}_{counter}"
        counter += 1

    # --------------------------------------------------------
    # CREATE MODEL SHEET
    # --------------------------------------------------------

    ws = wb.create_sheet(sheet_name)

    # Put important columns first
    preferred_columns = [
        "question_number",
        "benchmark_index",
        "unique_id",
        "subject",
        "level",
        "problem",
        "reference_answer",
        "model_answer",
        "mathematical_correct",
        "strict_correct",
        "elapsed_seconds",
        "extraction_method",
        "error",
        "model_solution",
    ]

    existing_preferred = [
        column for column in preferred_columns
        if column in df.columns
    ]

    remaining_columns = [
        column for column in df.columns
        if column not in existing_preferred
    ]

    df = df[existing_preferred + remaining_columns]

    # --------------------------------------------------------
    # WRITE HEADERS
    # --------------------------------------------------------

    for column_number, column_name in enumerate(df.columns, 1):

        cell = ws.cell(
            row=1,
            column=column_number,
            value=column_name
        )

        cell.font = Font(bold=True)
        cell.fill = PatternFill(
            fill_type="solid",
            fgColor="D9EAF7"
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    # --------------------------------------------------------
    # WRITE DATA
    # --------------------------------------------------------

    for row_number, row in enumerate(
        df.itertuples(index=False, name=None),
        2
    ):

        for column_number, value in enumerate(row, 1):

            # Convert NaN to blank
            if pd.isna(value):
                value = ""

            cell = ws.cell(
                row=row_number,
                column=column_number,
                value=value
            )

            # Keep long text readable
            if df.columns[column_number - 1] in [
                "problem",
                "reference_answer",
                "model_answer",
                "model_solution",
            ]:
                cell.alignment = Alignment(
                    vertical="top",
                    wrap_text=True
                )
            else:
                cell.alignment = Alignment(
                    vertical="top"
                )

    # --------------------------------------------------------
    # FORMATTING
    # --------------------------------------------------------

    # Freeze first row
    ws.freeze_panes = "A2"

    # Add filters
    ws.auto_filter.ref = ws.dimensions

    # Header height
    ws.row_dimensions[1].height = 25

    # Column widths
    for column_number, column_name in enumerate(
        df.columns,
        1
    ):

        letter = get_column_letter(column_number)

        if column_name == "problem":
            width = 50

        elif column_name == "model_solution":
            width = 60

        elif column_name in [
            "reference_answer",
            "model_answer",
        ]:
            width = 40

        elif column_name == "unique_id":
            width = 35

        elif column_name == "error":
            width = 30

        else:
            width = min(
                max(len(str(column_name)) + 3, 12),
                25
            )

        ws.column_dimensions[letter].width = width

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    total_questions = len(df)

    # Mathematical correctness
    if "mathematical_correct" in df.columns:

        mathematical_values = pd.to_numeric(
            df["mathematical_correct"],
            errors="coerce"
        )

        mathematical_correct = mathematical_values.fillna(0).sum()

    else:
        mathematical_correct = 0

    # Strict correctness
    if "strict_correct" in df.columns:

        strict_values = pd.to_numeric(
            df["strict_correct"],
            errors="coerce"
        )

        strict_correct = strict_values.fillna(0).sum()

    else:
        strict_correct = 0

    # Average time
    if "elapsed_seconds" in df.columns:

        time_values = pd.to_numeric(
            df["elapsed_seconds"],
            errors="coerce"
        )

        average_time = time_values.mean()

    else:
        average_time = 0

    # Errors
    if "error" in df.columns:

        errors = (
            df["error"]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        error_count = (errors != "").sum()

    else:
        error_count = 0

    # Accuracies
    if total_questions > 0:

        mathematical_accuracy = (
            mathematical_correct / total_questions
        )

        strict_accuracy = (
            strict_correct / total_questions
        )

    else:

        mathematical_accuracy = 0
        strict_accuracy = 0

    # Store summary
    summary_data.append({
        "Model": model_name,
        "Total Questions": total_questions,
        "Mathematically Correct": int(mathematical_correct),
        "Mathematical Accuracy": mathematical_accuracy,
        "Strict Correct": int(strict_correct),
        "Strict Accuracy": strict_accuracy,
        "Average Time (sec)": average_time,
        "Errors": int(error_count),
    })

    print(f"  Questions: {total_questions}")
    print(f"  Mathematical accuracy: {mathematical_accuracy:.2%}")
    print(f"  Strict accuracy: {strict_accuracy:.2%}")
    print()

# ============================================================
# SUMMARY SHEET
# ============================================================

summary_df = pd.DataFrame(summary_data)

if len(summary_df) == 0:
    print("ERROR: No valid CSV files were processed.")
    exit()

# Sort by mathematical accuracy
summary_df = summary_df.sort_values(
    by="Mathematical Accuracy",
    ascending=False
)

ws = wb.create_sheet("Summary", 0)

# ------------------------------------------------------------
# SUMMARY TITLE
# ------------------------------------------------------------

ws["A1"] = "SLM Model Evaluation — 500 Question Benchmark"
ws["A1"].font = Font(
    bold=True,
    size=16
)

# Merge title
last_column = len(summary_df.columns)

ws.merge_cells(
    start_row=1,
    start_column=1,
    end_row=1,
    end_column=last_column
)

# ------------------------------------------------------------
# SUMMARY HEADERS
# ------------------------------------------------------------

header_row = 3

for column_number, column_name in enumerate(
    summary_df.columns,
    1
):

    cell = ws.cell(
        row=header_row,
        column=column_number,
        value=column_name
    )

    cell.font = Font(bold=True)

    cell.fill = PatternFill(
        fill_type="solid",
        fgColor="B4C7E7"
    )

    cell.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

# ------------------------------------------------------------
# SUMMARY DATA
# ------------------------------------------------------------

for row_number, row in enumerate(
    summary_df.itertuples(index=False, name=None),
    header_row + 1
):

    for column_number, value in enumerate(row, 1):

        cell = ws.cell(
            row=row_number,
            column=column_number,
            value=value
        )

        cell.alignment = Alignment(
            vertical="center"
        )

# ------------------------------------------------------------
# PERCENTAGE FORMATTING
# ------------------------------------------------------------

for row in range(
    header_row + 1,
    ws.max_row + 1
):

    # Mathematical accuracy
    ws.cell(
        row=row,
        column=4
    ).number_format = "0.00%"

    # Strict accuracy
    ws.cell(
        row=row,
        column=6
    ).number_format = "0.00%"

    # Average time
    ws.cell(
        row=row,
        column=7
    ).number_format = "0.00"

# ------------------------------------------------------------
# SUMMARY FORMATTING
# ------------------------------------------------------------

ws.freeze_panes = "A4"

ws.auto_filter.ref = (
    f"A3:{get_column_letter(last_column)}{ws.max_row}"
)

# Column widths
for column_number, column_name in enumerate(
    summary_df.columns,
    1
):

    letter = get_column_letter(column_number)

    if column_name == "Model":
        width = 30

    else:
        width = 22

    ws.column_dimensions[letter].width = width

# ============================================================
# SAVE WORKBOOK
# ============================================================

wb.save(OUTPUT_FILE)

# ============================================================
# FINAL MESSAGE
# ============================================================

print("=" * 60)
print("SUCCESS!")
print("=" * 60)
print(f"Excel workbook created:")
print(f"  {OUTPUT_FILE}")
print()
print(f"Models processed: {len(summary_df)}")
print()

print("Sheets created:")

for sheet in wb.sheetnames:
    print(f"  - {sheet}")

print()
print("Open it with:")
print(f"  open {OUTPUT_FILE}")
print("=" * 60)