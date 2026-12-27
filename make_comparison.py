"""
Build comparison.csv from the three results files. Run: python make_comparison.py
"""

import csv
import json
from pathlib import Path

RUNS = [
    ("BM25 120-150 words", "results_before.csv", "run_info.json", "memory_before"),
    ("Embeddings 120-150 words", "results_after.csv", "run_info.json", "memory_after"),
    ("Embeddings 60-80 words", "results_chunk.csv", "run_info_chunk.json", "memory"),
]


def read_rows(name):
    path = Path(name)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # file was re-saved by Excel
        text = path.read_text(encoding="cp1252")
    return list(csv.DictReader(text.splitlines(keepends=True)))


def percent(rows, column):
    return round(100 * sum(int(r[column] or 0) for r in rows) / len(rows), 1)


columns = []
for label, results, info_file, memory_key in RUNS:
    rows = read_rows(results)
    answered = [r for r in rows if not r["error"].strip()]
    info = json.loads(Path(info_file).read_text(encoding="utf-8"))
    values = {"accuracy_percent": percent(rows, "correct")}
    for kind in ("easy", "hard", "absent"):
        values[f"{kind}_accuracy_percent"] = percent([r for r in rows if r["type"] == kind], "correct")
    values["made_up_percent"] = percent(rows, "made_up")
    values["questions_with_errors"] = len(rows) - len(answered)
    times = [float(r["time_seconds"]) for r in answered]
    values["average_time_seconds_answered"] = round(sum(times) / len(times), 2) if times else ""
    values["memory_used_gb"] = info.get(memory_key, {}).get("total_gb", "")
    columns.append((label, values))

with open("comparison.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["item"] + [label for label, _ in columns])
    for item in columns[0][1]:
        row = [item] + [values[item] for _, values in columns]
        writer.writerow(row)
        print(", ".join(map(str, row)))
