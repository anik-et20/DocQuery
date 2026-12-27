"""
Compare models on the same 25 questions (embeddings, 120-150 words, same prompt).

    python model_eval.py run "BTech.pdf" qwen3.5:2b
    python model_eval.py run "BTech.pdf" granite4.2:3b
    (check the needs_review rows in each results_model_*.csv)
    python model_eval.py report
"""

import csv
import json
import sys
from pathlib import Path

import evaluate
import rag

MODELS = ["granite4.2:3b", "qwen3.5:2b"]


def paths(model):
    tag = model.replace(":", "-")
    return Path(f"results_model_{tag}.csv"), Path(f"run_info_model_{tag}.json")


def read_rows(path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # file was re-saved by Excel
        text = path.read_text(encoding="cp1252")
    return list(csv.DictReader(text.splitlines(keepends=True)))


def unload_other_models(model):
    """Unload other chat models so they are not counted in memory."""
    for loaded in rag.ollama.ps().models:
        if loaded.model != model and not loaded.model.startswith(rag.EMBED_MODEL):
            rag.ollama.generate(model=loaded.model, keep_alive=0)
            print(f"Unloaded {loaded.model}")


def run(pdf, model):
    if "think=False" not in Path("rag.py").read_text(encoding="utf-8"):
        raise SystemExit("Add think=False to the ollama.chat call in rag.py first.")
    rag.LLM_MODEL = model  # for this run only; rag.py is not changed
    rag.TARGET_MIN_WORDS, rag.MAX_WORDS_PER_CHUNK = 120, 150
    results, info_file = paths(model)
    questions = read_rows(evaluate.QUESTIONS_CSV)

    index = rag.build_document_index(pdf.read_bytes(), pdf.name)
    unload_other_models(model)
    memory = evaluate._run_method(questions, index, method="embeddings", out_csv=results)
    info_file.write_text(json.dumps({"model": model, "memory": memory}, indent=2), encoding="utf-8")
    print(f"Saved {results}. Check the needs_review rows.")


def report():
    columns = []
    for model in MODELS:
        results, info_file = paths(model)
        if not results.exists():
            print(f"{model}: not run yet, left out")
            continue
        rows = read_rows(results)
        answered = [r for r in rows if not r["error"].strip()]
        values = evaluate._compute_metrics(rows)
        values["questions_with_errors"] = len(rows) - len(answered)
        times = [float(r["time_seconds"]) for r in answered]
        values["average_time_seconds"] = round(sum(times) / len(times), 2) if times else ""
        info = json.loads(info_file.read_text(encoding="utf-8"))
        values["memory_used_gb"] = info["memory"]["total_gb"]
        columns.append((model, values))
    if not columns:
        return

    with open("model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item"] + [model for model, _ in columns])
        for item in columns[0][1]:
            row = [item] + [values[item] for _, values in columns]
            writer.writerow(row)
            print(", ".join(map(str, row)))
    print("Saved model_comparison.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        run(Path(sys.argv[2]), sys.argv[3])
    else:
        print(__doc__)
