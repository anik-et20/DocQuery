"""
evaluate.py — Benchmark and reporting script for DocQuery.

Usage:
    python evaluate.py run --pdf "<file>.pdf"
    python evaluate.py report
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import ollama
import psutil

import rag

QUESTIONS_CSV = Path("questions.csv")
RESULTS_BEFORE_CSV = Path("results_before.csv")
RESULTS_AFTER_CSV = Path("results_after.csv")
RUN_INFO_JSON = Path("run_info.json")
SUMMARY_CSV = Path("summary.csv")
REPORT_MD = Path("report.md")

RESULT_FIELDS = [
    "id",
    "type",
    "question",
    "expected_answer",
    "expected_page",
    "actual_answer",
    "cited_pages",
    "retrieved_pages",
    "time_seconds",
    "error",
    "correct",
    "made_up",
    "needs_review",
]


def _get_memory_snapshot_gb() -> dict[str, Any]:
    """Measure Python RSS memory via psutil and loaded Ollama models via ollama.ps()."""
    proc_rss_gb = psutil.Process().memory_info().rss / (1024**3)
    ollama_models: list[dict[str, Any]] = []
    ollama_total_gb = 0.0

    try:
        ps_resp = ollama.ps()
        models = getattr(ps_resp, "models", None)
        if models is None and isinstance(ps_resp, dict):
            models = ps_resp.get("models", [])
        for m in models or []:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            size_bytes = getattr(m, "size", 0) or 0
            if isinstance(m, dict):
                name = name or m.get("model") or m.get("name")
                size_bytes = size_bytes or m.get("size", 0)
            size_gb = float(size_bytes) / (1024**3)
            ollama_total_gb += size_gb
            ollama_models.append({"model": str(name), "size_gb": round(size_gb, 3)})
    except Exception as exc:
        ollama_models.append({"error": str(exc)})

    return {
        "python_rss_gb": round(proc_rss_gb, 3),
        "ollama_loaded_gb": round(ollama_total_gb, 3),
        "total_gb": round(proc_rss_gb + ollama_total_gb, 3),
        "ollama_models": ollama_models,
    }


def _extract_key_tokens(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens (numbers or words >= 3 chars)."""
    tokens = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    return {t for t in tokens if t.isdigit() or len(t) >= 3}


def _suggest_grade(
    q_type: str,
    expected_answer: str,
    actual_answer: str,
    is_fixed_reply: bool,
    cited_text: str,
) -> tuple[int, int, str]:
    """
    Suggest (correct, made_up, needs_review) for a question result.
    - absent: fixed reply -> (1, 0, "no"); anything else -> (0, 1, "no")
    - easy/hard: fixed reply -> (0, 0, "no"); else compare against expected_answer & cited_text, needs_review="yes"
    """
    if q_type == "absent":
        if is_fixed_reply:
            return 1, 0, "no"
        return 0, 1, "no"

    if is_fixed_reply:
        return 0, 0, "no"

    exp_clean = expected_answer.strip().lower()
    ans_clean = actual_answer.strip().lower()

    # Exact substring match or high token overlap with expected_answer
    if exp_clean and exp_clean in ans_clean:
        suggested_correct = 1
    else:
        exp_tokens = _extract_key_tokens(expected_answer)
        ans_tokens = _extract_key_tokens(actual_answer)
        if not exp_tokens:
            suggested_correct = 0
        else:
            overlap_ratio = len(exp_tokens & ans_tokens) / len(exp_tokens)
            suggested_correct = 1 if overlap_ratio >= 0.6 else 0

    # Check if answer seems ungrounded relative to cited passage
    if suggested_correct == 1:
        suggested_made_up = 0
    else:
        ans_tokens = _extract_key_tokens(actual_answer)
        cite_tokens = _extract_key_tokens(cited_text)
        if ans_tokens and cite_tokens:
            grounded_ratio = len(ans_tokens & cite_tokens) / len(ans_tokens)
            suggested_made_up = 1 if grounded_ratio < 0.25 else 0
        else:
            suggested_made_up = 1

    return suggested_correct, suggested_made_up, "yes"


def _run_method(
    questions: list[dict[str, str]],
    index: rag.DocumentIndex,
    method: str,
    out_csv: Path,
) -> dict[str, Any]:
    """Run one untimed warm-up + all 25 questions for `method` and write `out_csv`."""
    print(f"\n--- Running {method.upper()} ({out_csv.name}) ---")

    # Untimed warm-up
    if questions:
        try:
            print("Warm-up query (untimed)...")
            rag.answer_question(questions[0]["question"], index, method=method)
        except Exception as exc:
            print(f"Warm-up warning: {exc}")

    rows: list[dict[str, Any]] = []
    for row in questions:
        qid = row["id"]
        qtype = row["type"].strip().lower()
        question = row["question"]
        expected_answer = row["expected_answer"]
        expected_page = row["expected_page"]

        actual_answer = ""
        cited_pages = ""
        retrieved_pages = ""
        time_seconds = 0.0
        error_msg = ""
        correct = 0
        made_up = 0
        needs_review = "no"

        try:
            retrieved = rag.retrieve_chunks(question, index, method=method, top_k=rag.TOP_K)
            retrieved_pages = ";".join(str(c.page) for c in retrieved if c.page is not None)

            res = rag.answer_question(question, index, method=method)
            actual_answer = res.answer
            cited_pages = ";".join(str(c.page) for c in res.citations if c.page is not None)
            time_seconds = round(res.response_time, 3)

            cited_text = "\n".join(c.text for c in res.citations)
            correct, made_up, needs_review = _suggest_grade(
                q_type=qtype,
                expected_answer=expected_answer,
                actual_answer=actual_answer,
                is_fixed_reply=res.is_fixed_reply,
                cited_text=cited_text,
            )
        except Exception as exc:
            error_msg = str(exc)
            correct = 0
            made_up = 0
            needs_review = "no"

        print(
            f"[{qid:>2}/{len(questions)}] ({qtype:<6}) "
            f"time={time_seconds:.2f}s correct={correct} made_up={made_up} "
            f"err={bool(error_msg)}"
        )

        rows.append(
            {
                "id": qid,
                "type": qtype,
                "question": question,
                "expected_answer": expected_answer,
                "expected_page": expected_page,
                "actual_answer": actual_answer,
                "cited_pages": cited_pages,
                "retrieved_pages": retrieved_pages,
                "time_seconds": time_seconds,
                "error": error_msg,
                "correct": correct,
                "made_up": made_up,
                "needs_review": needs_review,
            }
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    mem_snapshot = _get_memory_snapshot_gb()
    return mem_snapshot


def cmd_run(pdf_path: Path) -> None:
    """Execute COMMAND 1: build index, run BM25 and Embeddings, save CSVs & run_info.json."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not QUESTIONS_CSV.exists():
        raise FileNotFoundError(f"Questions file not found: {QUESTIONS_CSV}")

    with QUESTIONS_CSV.open("r", newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    pdf_bytes = pdf_path.read_bytes()
    file_hash = rag.compute_file_hash(pdf_bytes)

    print(f"Building index for {pdf_path.name}...")
    t0 = time.perf_counter()
    index = rag.build_document_index(pdf_bytes, pdf_path.name, file_hash=file_hash)
    build_time = round(time.perf_counter() - t0, 3)
    print(f"Index built in {build_time:.2f}s ({len(index.chunks)} chunks, {index.page_count} pages)")

    before_mem = _run_method(questions, index, method="bm25", out_csv=RESULTS_BEFORE_CSV)
    after_mem = _run_method(questions, index, method="embeddings", out_csv=RESULTS_AFTER_CSV)

    run_info = {
        "pdf_file": pdf_path.name,
        "file_hash": file_hash,
        "pages": index.page_count,
        "chunks": len(index.chunks),
        "model": rag.LLM_MODEL,
        "embed_model": rag.EMBED_MODEL,
        "chunk_size": f"{rag.TARGET_MIN_WORDS}-{rag.MAX_WORDS_PER_CHUNK} words",
        "top_k": rag.TOP_K,
        "embedding_build_time_seconds": build_time,
        "memory_before": before_mem,
        "memory_after": after_mem,
    }
    RUN_INFO_JSON.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_BEFORE_CSV}, {RESULTS_AFTER_CSV}, and {RUN_INFO_JSON}.")


def _compute_metrics(rows: list[dict[str, str]]) -> dict[str, float]:
    """Compute accuracy, per-type accuracy, made-up %, and average time from a results CSV."""
    total = len(rows) or 1
    correct_total = sum(int(r.get("correct") or 0) for r in rows)
    made_up_total = sum(int(r.get("made_up") or 0) for r in rows)
    avg_time = sum(float(r.get("time_seconds") or 0.0) for r in rows) / total

    def type_acc(qtype: str) -> float:
        subset = [r for r in rows if (r.get("type") or "").strip().lower() == qtype]
        if not subset:
            return 0.0
        return round(100.0 * sum(int(r.get("correct") or 0) for r in subset) / len(subset), 1)

    return {
        "accuracy_percent": round(100.0 * correct_total / total, 1),
        "easy_accuracy_percent": type_acc("easy"),
        "hard_accuracy_percent": type_acc("hard"),
        "absent_accuracy_percent": type_acc("absent"),
        "made_up_percent": round(100.0 * made_up_total / total, 1),
        "average_time_seconds": round(avg_time, 2),
    }


def _failure_rank(row: dict[str, str]) -> tuple[int, int]:
    """
    Priority order for worst failures:
    0 = made-up answer (made_up == 1)
    1 = wrong answer (correct == 0, made_up == 0, not fixed reply)
    2 = wrong refusal (correct == 0, fixed reply on easy/hard)
    """
    made_up = int(row.get("made_up") or 0)
    ans = (row.get("actual_answer") or "").strip()
    if made_up == 1:
        return (0, int(row.get("id") or 0))
    if ans != rag.FIXED_REPLY:
        return (1, int(row.get("id") or 0))
    return (2, int(row.get("id") or 0))


def _diagnose_failure(row: dict[str, str]) -> tuple[str, str]:
    """Return (likely_cause, next_fix) based on observed row fields."""
    err = (row.get("error") or "").strip()
    if err:
        return (
            f"Runtime error during evaluation: {err}",
            "Check Ollama service/model availability and inspect the failing query logs.",
        )

    ans = (row.get("actual_answer") or "").strip()
    qtype = (row.get("type") or "").strip().lower()
    exp_page = (row.get("expected_page") or "").strip()
    ret_pages = [p for p in (row.get("retrieved_pages") or "").split(";") if p]
    made_up = int(row.get("made_up") or 0)

    if qtype == "absent" and made_up == 1:
        return (
            "Model answered an absent question from nearby or partially related chunks instead of refusing.",
            "Tighten the system prompt or add a post-generation entity/support check.",
        )

    exp_page_list = [p.strip() for p in exp_page.split(";") if p.strip()]
    page_hit = any(p in ret_pages for p in exp_page_list) if exp_page_list else False

    if not page_hit and exp_page_list:
        return (
            f"Expected page ({exp_page}) was not in retrieved top-{rag.TOP_K} pages ({', '.join(ret_pages) or 'none'}).",
            "Try hybrid BM25 + embeddings retrieval or increase TOP_K / adjust chunk boundaries.",
        )

    if ans == rag.FIXED_REPLY:
        return (
            f"Retriever found relevant page(s) ({', '.join(ret_pages)}), but the model marked it unsupported.",
            "Clarify prompt instructions for multi-hop/numerical comparison or include slightly more context.",
        )

    return (
        "Relevant page was retrieved, but the model extracted an incomplete or imprecise answer.",
        "Refine the answer extraction prompt or check whether the answer spans adjacent chunks.",
    )


def cmd_report() -> None:
    """Execute COMMAND 2: generate summary.csv and report.md from results files."""
    if not RESULTS_BEFORE_CSV.exists() or not RESULTS_AFTER_CSV.exists():
        raise FileNotFoundError("Run `python evaluate.py run --pdf ...` first.")

    with RESULTS_BEFORE_CSV.open("r", newline="", encoding="utf-8") as f:
        before_rows = list(csv.DictReader(f))
    with RESULTS_AFTER_CSV.open("r", newline="", encoding="utf-8") as f:
        after_rows = list(csv.DictReader(f))

    run_info = json.loads(RUN_INFO_JSON.read_text(encoding="utf-8")) if RUN_INFO_JSON.exists() else {}

    m_before = _compute_metrics(before_rows)
    m_after = _compute_metrics(after_rows)

    mem_before = run_info.get("memory_before", {}).get("total_gb", "N/A")
    mem_after = run_info.get("memory_after", {}).get("total_gb", "N/A")

    summary_rows = [
        ("change_made", "BM25", "Embeddings (nomic-embed-text)"),
        ("model", run_info.get("model", rag.LLM_MODEL), run_info.get("model", rag.LLM_MODEL)),
        ("chunk_size", run_info.get("chunk_size", f"{rag.TARGET_MIN_WORDS}-{rag.MAX_WORDS_PER_CHUNK} words"), run_info.get("chunk_size", f"{rag.TARGET_MIN_WORDS}-{rag.MAX_WORDS_PER_CHUNK} words")),
        ("accuracy_percent", m_before["accuracy_percent"], m_after["accuracy_percent"]),
        ("easy_accuracy_percent", m_before["easy_accuracy_percent"], m_after["easy_accuracy_percent"]),
        ("hard_accuracy_percent", m_before["hard_accuracy_percent"], m_after["hard_accuracy_percent"]),
        ("absent_accuracy_percent", m_before["absent_accuracy_percent"], m_after["absent_accuracy_percent"]),
        ("made_up_percent", m_before["made_up_percent"], m_after["made_up_percent"]),
        ("average_time_seconds", m_before["average_time_seconds"], m_after["average_time_seconds"]),
        ("memory_used_gb", mem_before, mem_after),
    ]

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "before", "after"])
        writer.writerows(summary_rows)

    # Collect failures from "after" (embeddings) first, or combined if needed
    tagged_failures: list[tuple[str, dict[str, str]]] = []
    for r in after_rows:
        if int(r.get("correct") or 0) == 0:
            tagged_failures.append(("After (Embeddings)", r))
    if len(tagged_failures) < 3:
        for r in before_rows:
            if int(r.get("correct") or 0) == 0:
                tagged_failures.append(("Before (BM25)", r))

    tagged_failures.sort(key=lambda item: _failure_rank(item[1]))
    worst_three = tagged_failures[:3]

    lines = [
        "# DocQuery Evaluation Report",
        "",
        f"- **PDF:** {run_info.get('pdf_file', 'N/A')} ({run_info.get('pages', 'N/A')} pages, {run_info.get('chunks', 'N/A')} chunks)",
        f"- **Embedding build time:** {run_info.get('embedding_build_time_seconds', 'N/A')}s",
        "",
        "## Summary",
        "",
        "| item | before | after |",
        "| --- | --- | --- |",
    ]
    for item, b_val, a_val in summary_rows:
        lines.append(f"| {item} | {b_val} | {a_val} |")

    lines.extend(["", "## Three Worst Failures", ""])
    if not worst_three:
        lines.append("No failures recorded.")
    else:
        for idx, (run_label, row) in enumerate(worst_three, start=1):
            cause, fix = _diagnose_failure(row)
            lines.extend(
                [
                    f"### {idx}. Q{row.get('id')} ({row.get('type')}, {run_label})",
                    f"- **Question:** {row.get('question')}",
                    f"- **Expected:** {row.get('expected_answer')} (Page {row.get('expected_page') or 'N/A'})",
                    f"- **Actual:** {row.get('actual_answer') or row.get('error')}",
                    f"- **Retrieved pages:** {row.get('retrieved_pages') or 'None'} | **Cited pages:** {row.get('cited_pages') or 'None'}",
                    f"- **Likely cause:** {cause}",
                    f"- **Next fix:** {fix}",
                    "",
                ]
            )

    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {SUMMARY_CSV} and {REPORT_MD}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocQuery on questions.csv.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run all 25 questions with BM25 and Embeddings.")
    run_p.add_argument("--pdf", required=True, help="Path to the PDF file.")

    subparsers.add_parser("report", help="Generate summary.csv and report.md.")

    args = parser.parse_args()
    if args.command == "run":
        cmd_run(Path(args.pdf))
    elif args.command == "report":
        cmd_report()


if __name__ == "__main__":
    main()
