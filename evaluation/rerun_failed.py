"""
Rerun only the questions that have an error, and keep all other rows.
    python rerun_failed.py "BTech.pdf"
Looks for each results file here first, then in the "first" folder.
"""

import csv
import shutil
import sys
from pathlib import Path

import evaluate
import rag

# results file -> (search method, min words, max words)
RUNS = {
    "results_before.csv": ("bm25", 120, 150),
    "results_after.csv": ("embeddings", 120, 150),
    "results_chunk.csv": ("embeddings", 60, 80),
}


def read_rows(path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # file was re-saved by Excel
        text = path.read_text(encoding="cp1252")
    return list(csv.DictReader(text.splitlines(keepends=True)))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=evaluate.RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


pdf = Path(sys.argv[1])
pdf_bytes = pdf.read_bytes()

for name, (method, low, high) in RUNS.items():
    target = Path(name)
    source = target if target.exists() else Path("first") / name
    if not source.exists():
        print(f"{name}: not found, skipped")
        continue
    if source == target:
        shutil.copy(target, target.with_suffix(".backup.csv"))

    rows = read_rows(source)
    failed = [r for r in rows if (r.get("error") or "").strip()]
    write_rows(target, rows)
    print(f"\n{name}: {len(failed)} questions to rerun")
    if not failed:
        continue

    rag.TARGET_MIN_WORDS, rag.MAX_WORDS_PER_CHUNK = low, high
    index = rag.build_document_index(pdf_bytes, pdf.name)

    try:  # untimed warm-up
        rag.answer_question(failed[0]["question"], index, method=method)
    except Exception:
        pass

    for row in failed:
        try:
            result = rag.answer_question(row["question"], index, method=method)
            correct, made_up, review = evaluate._suggest_grade(
                row["type"].strip().lower(),
                row["expected_answer"],
                result.answer,
                result.is_fixed_reply,
                "\n".join(c.text for c in result.citations),
            )
            row.update(
                actual_answer=result.answer,
                cited_pages=";".join(str(c.page) for c in result.citations if c.page),
                time_seconds=round(result.response_time, 3),
                error="", correct=correct, made_up=made_up, needs_review=review,
            )
        except Exception as exc:
            row["error"] = str(exc)
        print(f"  Q{row['id']}: {row['error'] or 'done'}")
        write_rows(target, rows)  # save after every question
