"""
chunk_eval.py - Chunk size test for DocQuery, embeddings only.
Needs rag.py, evaluate.py and questions.csv in the same folder. Changes none of them.

    python chunk_eval.py run --pdf "<file>.pdf"            # default 60-80 words
    python chunk_eval.py run --pdf "<file>.pdf" --min 200 --max 250
    (check the needs_review rows in results_chunk.csv)
    python chunk_eval.py report
"""

import argparse
import csv
import json
import time
from pathlib import Path

import evaluate
import rag

NEW_CSV = Path("results_chunk.csv")
NEW_INFO = Path("run_info_chunk.json")
SUMMARY = Path("summary_chunk.csv")
BASE_CSV = evaluate.RESULTS_AFTER_CSV  # your earlier embeddings results
BASE_INFO = evaluate.RUN_INFO_JSON


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run(pdf, min_words, max_words):
    # Changes the sizes for this run only; rag.py on disk stays the same
    rag.TARGET_MIN_WORDS = min_words
    rag.MAX_WORDS_PER_CHUNK = max_words

    questions = read_csv(evaluate.QUESTIONS_CSV)
    start = time.perf_counter()
    index = rag.build_document_index(pdf.read_bytes(), pdf.name)
    build_time = round(time.perf_counter() - start, 2)
    print(f"{len(index.chunks)} chunks of {min_words}-{max_words} words")

    memory = evaluate._run_method(questions, index, method="embeddings", out_csv=NEW_CSV)
    info = {
        "pdf_file": pdf.name,
        "file_hash": index.file_hash,
        "chunks": len(index.chunks),
        "chunk_size": f"{min_words}-{max_words} words",
        "embedding_build_time_seconds": build_time,
        "memory": memory,
    }
    NEW_INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")

    errors = sum(1 for r in read_csv(NEW_CSV) if r["error"])
    if errors:
        print(f"WARNING: {errors} questions had errors. Fix them and run again.")
    print(f"Saved {NEW_CSV}. Check the needs_review rows, then run: python chunk_eval.py report")


def report():
    before, after = read_csv(BASE_CSV), read_csv(NEW_CSV)
    old = json.loads(BASE_INFO.read_text(encoding="utf-8"))
    new = json.loads(NEW_INFO.read_text(encoding="utf-8"))

    # A fair comparison needs the same document and the same questions
    if old.get("file_hash") != new["file_hash"]:
        raise SystemExit("The PDF differs from the one used for your earlier results.")
    if [r["question"] for r in before] != [r["question"] for r in after]:
        raise SystemExit("The questions differ from your earlier results.")

    m1, m2 = evaluate._compute_metrics(before), evaluate._compute_metrics(after)
    rows = [
        ("chunk_size", old.get("chunk_size"), new["chunk_size"]),
        ("number_of_chunks", old.get("chunks"), new["chunks"]),
        *[(key, m1[key], m2[key]) for key in m1],
        ("memory_used_gb", old.get("memory_after", {}).get("total_gb"), new["memory"]["total_gb"]),
    ]
    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "before", "after"])
        writer.writerows(rows)

    print(f"\n{'item':<26}{'before':<16}{'after'}")
    for item, a, b in rows:
        print(f"{item:<26}{str(a):<16}{b}")
    print(f"\nSaved {SUMMARY}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--min", type=int, default=60)
    parser.add_argument("--max", type=int, default=80)
    args = parser.parse_args()
    if args.command == "report":
        report()
    elif args.pdf:
        run(args.pdf, args.min, args.max)
    else:
        parser.error("run needs --pdf")
